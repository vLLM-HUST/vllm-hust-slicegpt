# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Modern SliceGPT compression, rotation, slicing, and artifact export for Qwen3.5/3.6/3.8.

Supports hybrid Gated DeltaNet (linear_attention) + Full Gated Attention
(full_attention) dense models of architecture ``Qwen3_5ForConditionalGeneration``
and ``Qwen3_5ForCausalLM`` (requires ``transformers >= 4.57`` / ``5.x``).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from vllm_hust_slicegpt.artifact import TOKENIZER_FILES, seal_directory

if TYPE_CHECKING:
    import torch
    from torch import nn

_DTYPE_NAMES = {
    "float16": "float16",
    "fp16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float32": "float32",
    "fp32": "float32",
}

_FP32_PRESERVE_SUFFIXES = (
    ".linear_attn.A_log",
    ".linear_attn.dt_bias",
    ".linear_attn.norm.weight",
)


def _round_dim(dim: int, round_interval: int, max_dim: int) -> int:
    if round_interval <= 0:
        raise ValueError("round_interval must be positive")
    rounded = max(round_interval, int(round(dim / round_interval)) * round_interval)
    return min(max_dim, rounded)


def build_layer_dims(
    hidden_size: int,
    layer_types: Sequence[str],
    *,
    sparsity: float,
    round_interval: int = 8,
    linear_sparsity: float | None = None,
    full_sparsity: float | None = None,
    protect_first: int = 0,
    protect_last: int = 0,
) -> dict:
    """Build a connected per-layer SliceGPT ``slicing_config`` dimension schedule."""
    n_layers = len(layer_types)
    if not (0.0 <= sparsity < 1.0):
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    s_lin = sparsity if linear_sparsity is None else linear_sparsity
    s_full = sparsity if full_sparsity is None else full_sparsity
    for val, label in ((s_lin, "linear_sparsity"), (s_full, "full_sparsity")):
        if not (0.0 <= val < 1.0):
            raise ValueError(f"{label} must be in [0, 1), got {val}")

    layer_widths: list[int] = []
    for idx, ltype in enumerate(layer_types):
        if idx < protect_first or idx >= n_layers - protect_last:
            s_i = 0.0
        elif ltype == "linear_attention":
            s_i = s_lin
        elif ltype == "full_attention":
            s_i = s_full
        else:
            raise ValueError(f"Unsupported layer_type: {ltype!r}")
        target = hidden_size if s_i == 0.0 else int(round(hidden_size * (1.0 - s_i)))
        layer_widths.append(_round_dim(target, round_interval, hidden_size))

    # Keep each layer's attention input/output and MLP input/output connected:
    # emb -> L0.ai -> L0.ao == L0.mi -> L0.mo == L1.ai -> ... -> L_{n-1}.mo == final
    attn_in = [layer_widths[i] for i in range(n_layers)]
    attn_out = [layer_widths[i] for i in range(n_layers)]
    mlp_in = [layer_widths[i] for i in range(n_layers)]
    mlp_out = [
        layer_widths[i + 1] if i + 1 < n_layers else layer_widths[i]
        for i in range(n_layers)
    ]
    return {
        "embedding_dim": attn_in[0],
        "final_norm_dim": mlp_out[-1],
        "attention_input_dims": attn_in,
        "attention_output_dims": attn_out,
        "mlp_input_dims": mlp_in,
        "mlp_output_dims": mlp_out,
    }


def _import_torch_and_qwen3_5():
    import torch
    import transformers
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5TextConfig,
    )
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        create_causal_mask,
        create_recurrent_attention_mask,
    )

    return (
        torch,
        transformers,
        Qwen3_5Config,
        Qwen3_5TextConfig,
        Qwen3_5ForCausalLM,
        create_causal_mask,
        create_recurrent_attention_mask,
    )


def _make_rmsn_class():
    import torch
    from torch import nn

    class Qwen3_5SliceGPTRMSN(nn.Module):
        def __init__(self, mean_dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.mean_dim = mean_dim
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            xf = x.to(torch.float32)
            variance = xf.pow(2).sum(-1, keepdim=True) / self.mean_dim
            return (xf * torch.rsqrt(variance + self.eps)).to(orig_dtype)

    return Qwen3_5SliceGPTRMSN


def _make_compressed_layer_class():
    import torch
    from torch import nn

    class CompressedQwen3_5DecoderLayer(nn.Module):
        """Wraps a fused Qwen3_5DecoderLayer with SliceGPT shortcut projections."""

        def __init__(
            self,
            inner: nn.Module,
            mean_dim: int,
            eps: float,
            rmsn_cls: type[nn.Module],
        ) -> None:
            super().__init__()
            self.block_type = inner.block_type
            if self.block_type == "linear_attention":
                self.linear_attn = inner.linear_attn
            elif self.block_type == "full_attention":
                self.self_attn = inner.self_attn
            else:
                raise ValueError(f"Unsupported block_type: {self.block_type!r}")
            self.mlp = inner.mlp
            self.input_layernorm = rmsn_cls(mean_dim, eps=eps)
            self.post_attention_layernorm = rmsn_cls(mean_dim, eps=eps)
            self.attn_shortcut_Q: nn.Parameter | None = None
            self.mlp_shortcut_Q: nn.Parameter | None = None

        def token_mixer_inputs(self) -> list[nn.Linear]:
            if self.block_type == "linear_attention":
                return [
                    self.linear_attn.in_proj_qkv,
                    self.linear_attn.in_proj_z,
                    self.linear_attn.in_proj_b,
                    self.linear_attn.in_proj_a,
                ]
            return [
                self.self_attn.q_proj,
                self.self_attn.k_proj,
                self.self_attn.v_proj,
            ]

        def token_mixer_output(self) -> nn.Linear:
            if self.block_type == "linear_attention":
                return self.linear_attn.out_proj
            return self.self_attn.o_proj

        def mlp_inputs(self) -> list[nn.Linear]:
            return [self.mlp.gate_proj, self.mlp.up_proj]

        def mlp_output(self) -> nn.Linear:
            return self.mlp.down_proj

        def run_token_mixer(
            self,
            hidden_states: torch.Tensor,
            *,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            position_ids: torch.Tensor | None,
        ) -> torch.Tensor:
            normed = self.input_layernorm(hidden_states)
            if self.block_type == "linear_attention":
                return self.linear_attn(
                    hidden_states=normed,
                    cache_params=None,
                    attention_mask=attention_mask,
                )
            out, _ = self.self_attn(
                hidden_states=normed,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                position_embeddings=position_embeddings,
            )
            return out

        def run_mlp(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.mlp(self.post_attention_layernorm(hidden_states))

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values=None,
            **kwargs,
        ) -> torch.Tensor:
            residual = hidden_states
            mixer_out = self.run_token_mixer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
            if self.attn_shortcut_Q is not None:
                residual = torch.matmul(
                    residual, self.attn_shortcut_Q.to(dtype=residual.dtype)
                )
            hidden_states = residual + mixer_out

            residual = hidden_states
            mlp_out = self.run_mlp(hidden_states)
            if self.mlp_shortcut_Q is not None:
                residual = torch.matmul(
                    residual, self.mlp_shortcut_Q.to(dtype=residual.dtype)
                )
            return residual + mlp_out

    return CompressedQwen3_5DecoderLayer


def load_qwen3_5_text_model(
    model_path: str | Path,
    *,
    dtype: str = "auto",
):
    """Load only the text language-model weights of a Qwen3.5/3.6/3.8 checkpoint on CPU."""
    (
        torch,
        _,
        Qwen3_5Config,
        Qwen3_5TextConfig,
        Qwen3_5ForCausalLM,
        _,
        _,
    ) = _import_torch_and_qwen3_5()
    from safetensors import safe_open

    model_dir = Path(model_path)
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    if "text_config" in raw_cfg:
        full_cfg = Qwen3_5Config.from_dict(raw_cfg)
        text_cfg = full_cfg.text_config
    else:
        text_cfg = Qwen3_5TextConfig.from_dict(raw_cfg)

    if dtype == "auto":
        cfg_dtype = getattr(text_cfg, "dtype", None) or raw_cfg.get(
            "text_config", raw_cfg
        ).get("dtype", "bfloat16")
        if isinstance(cfg_dtype, torch.dtype):
            target_dtype = cfg_dtype
        else:
            target_dtype = getattr(torch, _DTYPE_NAMES[str(cfg_dtype).lower()])
    else:
        target_dtype = getattr(torch, _DTYPE_NAMES[dtype.lower()])

    # Keep attention implementation deterministic for calibration/eval
    text_cfg._attn_implementation = "sdpa"
    text_cfg.use_cache = False

    # Construct empty model on meta then load only text weights from safetensors
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(text_cfg)

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            shard_to_keys.setdefault(shard, []).append(k)
    else:
        single = model_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(
                f"No model.safetensors or index found in {model_dir}"
            )
        with safe_open(single, framework="pt", device="cpu") as st:
            shard_to_keys = {single.name: list(st.keys())}

    state_dict: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(model_dir / shard, framework="pt", device="cpu") as st:
            for key in keys:
                if key.startswith("model.visual.") or key.startswith("mtp."):
                    continue
                if key.startswith("model.language_model."):
                    mapped = "model." + key[len("model.language_model.") :]
                else:
                    mapped = key
                tensor = st.get_tensor(key)
                if not any(mapped.endswith(suf) for suf in _FP32_PRESERVE_SUFFIXES):
                    tensor = tensor.to(dtype=target_dtype)
                state_dict[mapped] = tensor

    if "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"].clone()
    text_cfg.tie_word_embeddings = False

    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    # Rotary inv_freq buffers are not stored in checkpoints; initialize them on CPU.
    missing = [k for k in missing if not k.endswith(".inv_freq")]
    if missing or unexpected:
        raise RuntimeError(
            f"State dict mismatch loading Qwen3.5 text model: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    # Materialize rotary_emb buffers if still on meta
    if any(b.is_meta for b in model.model.rotary_emb.buffers()):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5TextRotaryEmbedding,
        )

        model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg)

    model.eval()
    return model, text_cfg, target_dtype


def _fuse_zero_centered_rmsnorm(norm: nn.Module, linears: Sequence[nn.Linear]) -> None:
    import torch

    for linear in linears:
        orig_dtype = linear.weight.dtype
        work_dtype = (
            torch.float32
            if orig_dtype in (torch.float16, torch.bfloat16)
            else torch.float64
        )
        scale = 1.0 + norm.weight.data.to(device="cpu", dtype=work_dtype)
        w = linear.weight.data.to(device="cpu", dtype=work_dtype)
        w.mul_(scale)
        linear.weight.data = w.to(dtype=orig_dtype)


def fuse_qwen3_5_layernorms(model: nn.Module) -> int:
    """Fuse zero-centered Qwen3_5RMSNorm (1 + weight) into adjacent linear layers.

    Leaves ``self_attn.q_norm``, ``self_attn.k_norm``, and ``linear_attn.norm`` intact.
    Returns ``original_hidden_size``.
    """
    import torch

    rmsn_cls = _make_rmsn_class()
    compressed_cls = _make_compressed_layer_class()

    orig_hidden = int(model.config.hidden_size)
    eps = float(model.config.rms_norm_eps)

    # Always untie lm_head before fusing final norm
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.data.clone())
    model.config.tie_word_embeddings = False

    new_layers = torch.nn.ModuleList()
    for layer in model.model.layers:
        if layer.block_type == "linear_attention":
            attn_inputs = [
                layer.linear_attn.in_proj_qkv,
                layer.linear_attn.in_proj_z,
                layer.linear_attn.in_proj_b,
                layer.linear_attn.in_proj_a,
            ]
        elif layer.block_type == "full_attention":
            attn_inputs = [
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
            ]
        else:
            raise ValueError(f"Unsupported block_type: {layer.block_type!r}")
        _fuse_zero_centered_rmsnorm(layer.input_layernorm, attn_inputs)
        _fuse_zero_centered_rmsnorm(
            layer.post_attention_layernorm,
            [layer.mlp.gate_proj, layer.mlp.up_proj],
        )
        new_layers.append(compressed_cls(layer, orig_hidden, eps, rmsn_cls))

    model.model.layers = new_layers
    _fuse_zero_centered_rmsnorm(model.model.norm, [model.lm_head])
    model.model.norm = rmsn_cls(orig_hidden, eps=eps)
    return orig_hidden


def _pca_from_signals(
    signals: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor | None],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute descending eigenvectors Q of sum(X^T X) in float64 (or float32 on NPU)."""
    import torch

    work_dtype = torch.float32 if device.type == "npu" else torch.float64
    dim = signals[0].shape[-1]
    H = torch.zeros((dim, dim), device=device, dtype=work_dtype)
    for x, mask in zip(signals, masks, strict=True):
        x_dev = x.to(device=device, dtype=work_dtype)
        if mask is not None:
            m = mask.to(device=device, dtype=work_dtype).unsqueeze(-1)
            x_dev = x_dev * m
        x2 = x_dev.reshape(-1, dim)
        H.addmm_(x2.T, x2)
    damp = 1e-8 * torch.diag(H).mean().clamp_min(1e-12)
    H.diagonal().add_(damp)
    eig_vals, eig_vecs = torch.linalg.eigh(H)
    idx = torch.argsort(eig_vals, descending=True)
    return eig_vals[idx], eig_vecs[:, idx]


def _rotate_linear_in(
    linears: Sequence[nn.Linear],
    Q_slice: torch.Tensor,
    device: torch.device,
    row_chunk: int = 32768,
) -> None:
    """Right-multiply W by Q_slice [D, d] -> W' [out, d] in memory-bounded row chunks."""
    import torch

    work_dtype = Q_slice.dtype
    d_out = int(Q_slice.shape[1])
    for lin in linears:
        orig_dtype = lin.weight.dtype
        n_rows = lin.weight.shape[0]
        if n_rows <= row_chunk:
            w = lin.weight.data.to(device=device, dtype=work_dtype)
            lin.weight.data = torch.matmul(w, Q_slice).to(
                device="cpu", dtype=orig_dtype
            )
        else:
            out = torch.empty((n_rows, d_out), dtype=orig_dtype, device="cpu")
            for start in range(0, n_rows, row_chunk):
                end = min(start + row_chunk, n_rows)
                w = lin.weight.data[start:end].to(device=device, dtype=work_dtype)
                out[start:end] = torch.matmul(w, Q_slice).to(
                    device="cpu", dtype=orig_dtype
                )
            lin.weight.data = out
        lin.in_features = d_out


def _rotate_linear_out(
    linear: nn.Linear, Q_slice: torch.Tensor, device: torch.device
) -> None:
    """Left-multiply W by Q_slice^T [d, D] -> W' [d, in]."""
    import torch

    work_dtype = Q_slice.dtype
    orig_dtype = linear.weight.dtype
    w = linear.weight.data.to(device=device, dtype=work_dtype)
    linear.weight.data = torch.matmul(Q_slice.T, w).to(device="cpu", dtype=orig_dtype)
    if linear.bias is not None:
        b = linear.bias.data.to(device=device, dtype=work_dtype)
        linear.bias.data = torch.matmul(Q_slice.T, b).to(device="cpu", dtype=orig_dtype)
    linear.out_features = int(Q_slice.shape[1])


def _prepare_batch_context(
    model: nn.Module,
    batch_inputs: torch.Tensor,
    attention_mask: torch.Tensor | None,
    device: torch.device,
):
    (_, _, _, _, _, create_causal_mask, create_recurrent_attention_mask) = (
        _import_torch_and_qwen3_5()
    )
    import torch

    bsz, seq_len = batch_inputs.shape[:2]
    pos_1d = torch.arange(seq_len, device=device)
    position_ids = pos_1d.view(1, 1, -1).expand(4, bsz, -1)
    text_position_ids = position_ids[0]
    mrope_position_ids = position_ids[1:]

    attn_mask_dev = (
        attention_mask.to(device=device) if attention_mask is not None else None
    )
    mask_kwargs = {
        "config": model.config,
        "inputs_embeds": batch_inputs,
        "attention_mask": attn_mask_dev,
        "past_key_values": None,
        "position_ids": text_position_ids,
    }
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    model.model.rotary_emb.to(device)
    position_embeddings = model.model.rotary_emb(batch_inputs, mrope_position_ids)
    return position_embeddings, masks, text_position_ids


def rotate_and_slice_qwen3_5(
    model: nn.Module,
    calibration_batches: Sequence[dict[str, torch.Tensor]],
    slicing_config: dict,
    *,
    device: str | torch.device = "cpu",
    verbose: bool = True,
) -> int:
    """Fuse norms, then sequentially calibrate PCA, rotate, and slice Qwen3.5 layers.

    Keeps the full model on CPU and streams one layer at a time to ``device`` so
    27B models need < 8 GB of accelerator memory.
    """
    import torch

    dev = torch.device(device)
    work_dtype = torch.float32 if dev.type == "npu" else torch.float64

    model.eval()
    orig_hidden = fuse_qwen3_5_layernorms(model)
    param_dtype = model.model.embed_tokens.weight.dtype

    # Collect layer-0 input signals (CPU)
    inps: list[torch.Tensor] = []
    ignore_masks: list[torch.Tensor | None] = []
    with torch.no_grad():
        for batch in calibration_batches:
            ids = batch["input_ids"].to(device="cpu")
            inps.append(model.model.embed_tokens(ids).detach().cpu())
            ignore_masks.append(batch.get("attention_mask"))

        # Step 0: Embedding PCA & rotation
        _, Q0 = _pca_from_signals(inps, ignore_masks, device=dev)
        d_emb = int(slicing_config["embedding_dim"])
        Q_prev = Q0[:, :d_emb].contiguous()  # [D, d_emb] on dev (work_dtype)

        # Rotate & slice embed_tokens in chunks so large vocabularies stay < 1 GB VRAM
        emb_orig = model.model.embed_tokens.weight.data
        n_vocab = emb_orig.shape[0]
        emb_out = torch.empty((n_vocab, d_emb), dtype=param_dtype, device="cpu")
        for start in range(0, n_vocab, 16384):
            end = min(start + 16384, n_vocab)
            w_chunk = emb_orig[start:end].to(device=dev, dtype=work_dtype)
            emb_out[start:end] = torch.matmul(w_chunk, Q_prev).to(
                device="cpu", dtype=param_dtype
            )
        model.model.embed_tokens.weight.data = emb_out
        model.model.embed_tokens.embedding_dim = d_emb
        del emb_orig

        # Project layer-0 inputs into rotated subspace
        Q_prev_p = Q_prev.to(dtype=param_dtype)
        inps = [
            torch.matmul(x.to(device=dev, dtype=param_dtype), Q_prev_p).cpu()
            for x in inps
        ]

        n_layers = len(model.model.layers)
        for idx, layer in enumerate(model.model.layers):
            d_ai = int(slicing_config["attention_input_dims"][idx])
            d_ao = int(slicing_config["attention_output_dims"][idx])
            d_mi = int(slicing_config["mlp_input_dims"][idx])
            d_mo = int(slicing_config["mlp_output_dims"][idx])
            assert d_ai == Q_prev.shape[1] and d_ao == d_mi

            # Rotate & slice token mixer inputs using Q_prev [D, d_ai]
            _rotate_linear_in(layer.token_mixer_inputs(), Q_prev, dev)

            # Move only this layer to device and run token mixer to gather mid signals
            layer.to(dev)
            Q_prev_T_p = Q_prev.T.to(dtype=param_dtype)  # [d_ai, D]
            mid_signals: list[torch.Tensor] = []
            for b_idx, x_cpu in enumerate(inps):
                x_dev = x_cpu.to(device=dev, dtype=param_dtype)
                pos_emb, mask_map, text_pos = _prepare_batch_context(
                    model, x_dev, ignore_masks[b_idx], dev
                )
                mixer_out = layer.run_token_mixer(
                    x_dev,
                    position_embeddings=pos_emb,
                    attention_mask=mask_map[layer.block_type],
                    position_ids=text_pos,
                )
                # Map residual back to full D-dim space via Q_prev^T and add mixer_out
                h_mid = torch.matmul(x_dev, Q_prev_T_p) + mixer_out
                mid_signals.append(h_mid.cpu())

            # PCA on mid_signals -> Q_mid [D, d_ao]
            _, Q_mid_full = _pca_from_signals(mid_signals, ignore_masks, device=dev)
            Q_mid = Q_mid_full[:, :d_ao].contiguous()

            # Compute attn_shortcut_Q = Q_prev^T @ Q_mid [d_ai, d_ao]
            layer.attn_shortcut_Q = torch.nn.Parameter(
                torch.matmul(Q_prev.T, Q_mid).to(device="cpu", dtype=param_dtype)
            )
            # Rotate & slice token mixer output and MLP inputs
            layer.to("cpu")
            _rotate_linear_out(layer.token_mixer_output(), Q_mid, dev)
            _rotate_linear_in(layer.mlp_inputs(), Q_mid, dev)

            # Project mid_signals into Q_mid subspace and run MLP to gather out_signals
            Q_mid_p = Q_mid.to(dtype=param_dtype)
            Q_mid_T_p = Q_mid.T.to(dtype=param_dtype)
            layer.to(dev)
            out_signals: list[torch.Tensor] = []
            for h_mid_cpu in mid_signals:
                h_mid_rot = torch.matmul(
                    h_mid_cpu.to(device=dev, dtype=param_dtype), Q_mid_p
                )
                mlp_out = layer.run_mlp(h_mid_rot)
                h_out = torch.matmul(h_mid_rot, Q_mid_T_p) + mlp_out
                out_signals.append(h_out.cpu())
            del mid_signals

            # PCA on out_signals -> Q_out [D, d_mo]
            _, Q_out_full = _pca_from_signals(out_signals, ignore_masks, device=dev)
            Q_out = Q_out_full[:, :d_mo].contiguous()

            layer.mlp_shortcut_Q = torch.nn.Parameter(
                torch.matmul(Q_mid.T, Q_out).to(device="cpu", dtype=param_dtype)
            )
            layer.to("cpu")
            _rotate_linear_out(layer.mlp_output(), Q_out, dev)

            # Project out_signals into Q_out subspace for the next layer
            Q_out_p = Q_out.to(dtype=param_dtype)
            inps = [
                torch.matmul(h_cpu.to(device=dev, dtype=param_dtype), Q_out_p).cpu()
                for h_cpu in out_signals
            ]
            del out_signals
            Q_prev = Q_out

            if verbose and ((idx + 1) % 8 == 0 or idx + 1 == n_layers):
                print(
                    f"[slicegpt-qwen35] rotated layer {idx + 1}/{n_layers} "
                    f"({layer.block_type}, dims={d_ai}->{d_ao}->{d_mo})",
                    flush=True,
                )
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        # Rotate & slice lm_head using final Q_prev [D, d_final]
        assert int(slicing_config["final_norm_dim"]) == Q_prev.shape[1]
        _rotate_linear_in([model.lm_head], Q_prev, dev)

        model.config.hidden_size = d_emb
        model.model.rotary_emb.to("cpu")
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return orig_hidden


def evaluate_ppl_streaming(
    model: nn.Module,
    token_chunks: Sequence[torch.Tensor],
    *,
    device: str | torch.device = "cpu",
) -> float:
    """Compute exact language-modeling perplexity on ``token_chunks`` (shape [1, T]).

    Streams one layer at a time to ``device`` so 27B evaluation needs < 8 GB VRAM.
    """
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    model.eval()
    param_dtype = model.model.embed_tokens.weight.dtype

    # Embed all chunks on CPU first
    hidden_list: list[torch.Tensor] = []
    with torch.no_grad():
        for chunk in token_chunks:
            hidden_list.append(model.model.embed_tokens(chunk.cpu()).detach().cpu())

        for layer in model.model.layers:
            layer.to(dev)
            next_list: list[torch.Tensor] = []
            for h_cpu in hidden_list:
                h_dev = h_cpu.to(device=dev, dtype=param_dtype)
                pos_emb, mask_map, text_pos = _prepare_batch_context(
                    model, h_dev, None, dev
                )
                out = layer(
                    h_dev,
                    position_embeddings=pos_emb,
                    attention_mask=mask_map[layer.block_type],
                    position_ids=text_pos,
                )
                next_list.append(out.cpu())
            layer.to("cpu")
            hidden_list = next_list
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        model.model.norm.to(dev)
        model.lm_head.to(dev)
        total_nll = 0.0
        total_tokens = 0
        for chunk, h_cpu in zip(token_chunks, hidden_list, strict=True):
            h_dev = model.model.norm(h_cpu.to(device=dev, dtype=param_dtype))
            logits = model.lm_head(h_dev).float()
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = chunk[:, 1:].to(device=dev).contiguous()
            nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(shift_labels.numel())
        model.model.norm.to("cpu")
        model.lm_head.to("cpu")
        model.model.rotary_emb.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return math.exp(total_nll / total_tokens)


def export_qwen3_5_artifact(
    model: nn.Module,
    *,
    original_hidden_size: int,
    slicing_config: dict,
    out_dir: str | Path,
    base_model_dir: str | Path | None,
    base_model_id: str,
    base_revision: str,
    model_license: str,
    calibration: dict,
    max_shard_bytes: int = 4_500_000_000,
) -> Path:
    """Atomically write and seal a canonical ``slicegpt-artifact/1`` for Qwen3.5/3.8."""
    import torch
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"Output directory already exists: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    param_dtype = model.model.embed_tokens.weight.dtype
    dtype_str = {
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
        torch.float32: "float32",
    }[param_dtype]

    cfg = model.config
    sc = dict(slicing_config)
    sc["attn_head_dim"] = int(cfg.head_dim)

    out_cfg = cfg.to_dict()
    out_cfg.pop("auto_map", None)
    out_cfg.pop("quantization_config", None)
    out_cfg["architectures"] = ["SliceGPTQwen3_5ForCausalLM"]
    out_cfg["model_type"] = "qwen3_5_text"
    out_cfg["hidden_size"] = int(sc["embedding_dim"])
    out_cfg["head_dim"] = int(cfg.head_dim)
    out_cfg["tie_word_embeddings"] = False
    out_cfg["torch_dtype"] = dtype_str
    out_cfg["dtype"] = dtype_str
    out_cfg["attn_output_gate"] = bool(getattr(cfg, "attn_output_gate", True))
    out_cfg["slicing_config"] = sc

    # Collect exact canonical tensor map
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": model.model.embed_tokens.weight.data.detach()
        .cpu()
        .contiguous(),
        "lm_head.weight": model.lm_head.weight.data.detach().cpu().contiguous(),
    }
    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}"
        if layer.block_type == "linear_attention":
            la = layer.linear_attn
            tensors[f"{p}.linear_attn.in_proj_qkv.weight"] = (
                la.in_proj_qkv.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.in_proj_z.weight"] = (
                la.in_proj_z.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.in_proj_b.weight"] = (
                la.in_proj_b.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.in_proj_a.weight"] = (
                la.in_proj_a.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.conv1d.weight"] = (
                la.conv1d.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.A_log"] = (
                la.A_log.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.dt_bias"] = (
                la.dt_bias.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.norm.weight"] = (
                la.norm.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.linear_attn.out_proj.weight"] = (
                la.out_proj.weight.data.detach().cpu().contiguous()
            )
        else:
            sa = layer.self_attn
            tensors[f"{p}.self_attn.q_proj.weight"] = (
                sa.q_proj.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.self_attn.k_proj.weight"] = (
                sa.k_proj.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.self_attn.v_proj.weight"] = (
                sa.v_proj.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.self_attn.o_proj.weight"] = (
                sa.o_proj.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.self_attn.q_norm.weight"] = (
                sa.q_norm.weight.data.detach().cpu().contiguous()
            )
            tensors[f"{p}.self_attn.k_norm.weight"] = (
                sa.k_norm.weight.data.detach().cpu().contiguous()
            )
        tensors[f"{p}.mlp.gate_proj.weight"] = (
            layer.mlp.gate_proj.weight.data.detach().cpu().contiguous()
        )
        tensors[f"{p}.mlp.up_proj.weight"] = (
            layer.mlp.up_proj.weight.data.detach().cpu().contiguous()
        )
        tensors[f"{p}.mlp.down_proj.weight"] = (
            layer.mlp.down_proj.weight.data.detach().cpu().contiguous()
        )
        tensors[f"{p}.attn_shortcut_Q"] = (
            layer.attn_shortcut_Q.data.detach().cpu().contiguous()
        )
        tensors[f"{p}.mlp_shortcut_Q"] = (
            layer.mlp_shortcut_Q.data.detach().cpu().contiguous()
        )

    total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())

    tmp_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_path.name}.tmp-", dir=str(out_path.parent))
    )
    try:
        (tmp_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
        if total_bytes <= max_shard_bytes:
            save_file(tensors, str(tmp_dir / "model.safetensors"))
        else:
            shards: list[dict[str, torch.Tensor]] = []
            cur: dict[str, torch.Tensor] = {}
            cur_bytes = 0
            for k, t in tensors.items():
                nbytes = t.numel() * t.element_size()
                if cur and cur_bytes + nbytes > max_shard_bytes:
                    shards.append(cur)
                    cur = {}
                    cur_bytes = 0
                cur[k] = t
                cur_bytes += nbytes
            if cur:
                shards.append(cur)

            weight_map: dict[str, str] = {}
            n_shards = len(shards)
            for idx, shard_dict in enumerate(shards, start=1):
                fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
                save_file(shard_dict, str(tmp_dir / fname))
                for k in shard_dict:
                    weight_map[k] = fname
            (tmp_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": total_bytes},
                        "weight_map": weight_map,
                    },
                    indent=2,
                )
                + "\n"
            )

        if base_model_dir is not None:
            src = Path(base_model_dir)
            for tok_file in (*TOKENIZER_FILES, "chat_template.jinja"):
                candidate = src / tok_file
                if candidate.is_file():
                    shutil.copy2(candidate, tmp_dir / tok_file)

        seal_directory(
            tmp_dir,
            original_hidden_size=original_hidden_size,
            base_model_id=base_model_id,
            base_revision=base_revision,
            model_license=model_license,
            calibration=calibration,
        )
        tmp_dir.rename(out_path)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return out_path


def _load_calibration_from_json_chunks(
    tokenizer,
    chunks_path: Path,
    *,
    nsamples: int,
    seqlen: int,
    seed: int,
):
    import random

    import torch

    texts = json.loads(chunks_path.read_text())
    if isinstance(texts, dict) and "chunks" in texts:
        texts = texts["chunks"]
    if (
        not isinstance(texts, list)
        or not texts
        or not all(isinstance(t, str) for t in texts)
    ):
        raise ValueError(
            f"{chunks_path} must contain a JSON list of raw text strings "
            "(not pre-tokenized integer ID lists)"
        )
    joined = "\n\n".join(texts)
    ids = tokenizer(joined, return_tensors="pt", add_special_tokens=False).input_ids[0]
    rng = random.Random(seed)
    max_start = max(1, int(ids.numel()) - seqlen - 1)
    batches = []
    for _ in range(nsamples):
        start = rng.randint(0, max_start)
        sample = ids[start : start + seqlen].unsqueeze(0)
        batches.append({"input_ids": sample, "attention_mask": torch.ones_like(sample)})
    return batches


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compress and export a Qwen3.5/3.6/3.8 dense model to slicegpt-artifact/1."
    )
    p.add_argument("--model-path", required=True, help="Local HF model directory.")
    p.add_argument("--out-dir", required=True, help="Output artifact directory.")
    p.add_argument("--base-model-id", required=True, help="Canonical HF model id.")
    p.add_argument(
        "--base-revision", required=True, help="Immutable base model revision."
    )
    p.add_argument("--model-license", required=True, help="Base model license.")
    p.add_argument(
        "--sparsity", type=float, default=0.20, help="Target residual sparsity."
    )
    p.add_argument(
        "--linear-sparsity",
        type=float,
        default=None,
        help="Optional override sparsity for linear_attention (GDN) layers.",
    )
    p.add_argument(
        "--full-sparsity",
        type=float,
        default=None,
        help="Optional override sparsity for full_attention layers.",
    )
    p.add_argument(
        "--protect-first",
        type=int,
        default=0,
        help="Number of initial layers kept at 0%% sparsity.",
    )
    p.add_argument(
        "--protect-last",
        type=int,
        default=0,
        help="Number of final layers kept at 0%% sparsity.",
    )
    p.add_argument(
        "--round-interval",
        type=int,
        default=64,
        help="Round sliced residual dimensions to multiples of this value.",
    )
    p.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "bfloat16", "float16", "float32"),
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--cal-chunks-json",
        required=True,
        help="Path to JSON text list for offline calibration.",
    )
    p.add_argument("--cal-dataset-name", default="wikitext2")
    p.add_argument("--cal-dataset-revision", default="not-recorded")
    p.add_argument("--cal-dataset-license", default="cc-by-sa-4.0")
    p.add_argument("--cal-nsamples", type=int, default=128)
    p.add_argument("--cal-seqlen", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-shard-gb", type=float, default=4.5)
    p.add_argument(
        "--eval-ppl-chunks",
        type=int,
        default=0,
        help="If > 0, evaluate reference PPL on N non-overlapping chunks after slicing.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    (_, transformers, _, _, _, _, _) = _import_torch_and_qwen3_5()

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path)
    model, text_cfg, _ = load_qwen3_5_text_model(args.model_path, dtype=args.dtype)
    sc = build_layer_dims(
        int(text_cfg.hidden_size),
        list(text_cfg.layer_types),
        sparsity=args.sparsity,
        round_interval=args.round_interval,
        linear_sparsity=args.linear_sparsity,
        full_sparsity=args.full_sparsity,
        protect_first=args.protect_first,
        protect_last=args.protect_last,
    )
    batches = _load_calibration_from_json_chunks(
        tokenizer,
        Path(args.cal_chunks_json),
        nsamples=args.cal_nsamples,
        seqlen=args.cal_seqlen,
        seed=args.seed,
    )
    orig_hidden = rotate_and_slice_qwen3_5(
        model, batches, sc, device=args.device, verbose=True
    )
    if args.eval_ppl_chunks > 0:
        eval_texts = json.loads(Path(args.cal_chunks_json).read_text())
        if isinstance(eval_texts, dict) and "chunks" in eval_texts:
            eval_texts = eval_texts["chunks"]
        joined = "\n\n".join(str(t) for t in eval_texts)
        ids = tokenizer(
            joined, return_tensors="pt", add_special_tokens=False
        ).input_ids[0]
        chunks = [
            ids[i * args.cal_seqlen : (i + 1) * args.cal_seqlen].unsqueeze(0)
            for i in range(args.eval_ppl_chunks)
            if (i + 1) * args.cal_seqlen <= ids.numel()
        ]
        ppl = evaluate_ppl_streaming(model, chunks, device=args.device)
        print(f"[slicegpt-qwen35] reference PPL ({len(chunks)} chunks): {ppl:.4f}")

    calibration = {
        "dataset": args.cal_dataset_name,
        "dataset_revision": args.cal_dataset_revision,
        "dataset_license": args.cal_dataset_license,
        "nsamples": args.cal_nsamples,
        "seqlen": args.cal_seqlen,
        "seed": args.seed,
        "sparsity": args.sparsity,
        "linear_sparsity": args.linear_sparsity,
        "full_sparsity": args.full_sparsity,
        "protect_first": args.protect_first,
        "protect_last": args.protect_last,
        "round_interval": args.round_interval,
    }
    export_qwen3_5_artifact(
        model,
        original_hidden_size=orig_hidden,
        slicing_config=sc,
        out_dir=args.out_dir,
        base_model_dir=args.model_path,
        base_model_id=args.base_model_id,
        base_revision=args.base_revision,
        model_license=args.model_license,
        calibration=calibration,
        max_shard_bytes=int(args.max_shard_gb * 1e9),
    )
    print(f"[slicegpt-qwen35] exported validated artifact to {args.out_dir}")


if __name__ == "__main__":
    main()
