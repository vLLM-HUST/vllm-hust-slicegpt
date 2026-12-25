# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only SliceGPT-compressed Qwen3.5/3.6/3.8 dense hybrid model."""

from __future__ import annotations

import copy
import os
from collections.abc import Iterable

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsMRoPE,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.utils import (
    extract_layer_index,
    make_layers,
    maybe_prefix,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_hust_slicegpt.artifact import checked_weights, validate_config
from vllm_hust_slicegpt.compatibility import check_backend, check_execution_config
from vllm_hust_slicegpt.models.fused_ops import (
    cuda_side_stream,
    fused_add_rms_norm,
    fused_rmsn_available,
    npu_direct_linear,
    npu_swiglu,
    pretranspose_nd_weight,
    residual_project,
    rms_norm,
    slicegpt_rmsn,
    stock_rmsn_eps,
    stock_rmsn_scale,
)


class SliceGPTRMSN(nn.Module):
    def __init__(self, mean_dim: int, eps: float) -> None:
        super().__init__()
        self.mean_dim = mean_dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if fused_rmsn_available(x):
            return slicegpt_rmsn(x, self.mean_dim, self.eps)
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        variance = xf.pow(2).sum(-1, keepdim=True) / self.mean_dim
        return (xf * torch.rsqrt(variance + self.eps)).to(orig_dtype)


class SliceGPTQwen3_5MLP(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        intermediate_size: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=input_size,
            output_sizes=[intermediate_size] * 2,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=output_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()
        self._fast_linear = False
        self._gu_w_t: torch.Tensor | None = None
        self._dn_w_t: torch.Tensor | None = None

    def enable_npu_fast_linear(self) -> None:
        if self._fast_linear:
            return
        gu_t = pretranspose_nd_weight(self.gate_up_proj.weight)
        if gu_t is None:
            return
        dn_t = pretranspose_nd_weight(self.down_proj.weight)
        if dn_t is None:
            self.gate_up_proj.weight.data = gu_t.t().contiguous()
            return
        self._gu_w_t = gu_t
        self._dn_w_t = dn_t
        self._fast_linear = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fast_linear:
            x = npu_direct_linear(x, self._gu_w_t)
            x = npu_swiglu(x)
            return npu_direct_linear(x, self._dn_w_t)
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class SliceGPTQwen3_5DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        sc = config.slicing_config
        idx = extract_layer_index(prefix)

        self.layer_type = layer_type
        self.layer_idx = idx

        attn_in = sc["attention_input_dims"][idx]
        attn_out = sc["attention_output_dims"][idx]
        mlp_in = sc["mlp_input_dims"][idx]
        mlp_out = sc["mlp_output_dims"][idx]

        # Build a per-layer shallow config copy with hidden_size=attn_in so native
        # vLLM QwenGatedDeltaNetAttention and Qwen3NextAttention instantiate with
        # the exact sliced input projection width.
        layer_cfg = copy.copy(config)
        layer_cfg.hidden_size = attn_in

        if self.layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config=layer_cfg,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=True,
            )
            if attn_out != attn_in:
                self.linear_attn.out_proj = RowParallelLinear(
                    self.linear_attn.value_dim,
                    attn_out,
                    bias=False,
                    input_is_parallel=True,
                    reduce_results=True,
                    quant_config=None,
                    prefix=f"{prefix}.linear_attn.out_proj",
                )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                layer_cfg,
                model_config=vllm_config.model_config,
                cache_config=vllm_config.cache_config,
                quant_config=None,
                prefix=f"{prefix}.self_attn",
                reduce_results=True,
            )
            if attn_out != attn_in:
                self.self_attn.o_proj = RowParallelLinear(
                    self.self_attn.total_num_heads * self.self_attn.head_dim,
                    attn_out,
                    bias=False,
                    reduce_results=True,
                    quant_config=None,
                    prefix=f"{prefix}.self_attn.o_proj",
                )
        else:
            raise ValueError(f"Invalid layer_type: {self.layer_type!r}")

        self.mlp = SliceGPTQwen3_5MLP(
            input_size=mlp_in,
            output_size=mlp_out,
            intermediate_size=config.intermediate_size,
            prefix=f"{prefix}.mlp",
        )

        orig_hidden = config.slicegpt_artifact["original_hidden_size"]
        eps = config.rms_norm_eps
        self.input_layernorm = SliceGPTRMSN(orig_hidden, eps=eps)
        self.post_attention_layernorm = SliceGPTRMSN(orig_hidden, eps=eps)
        self.attn_shortcut_Q = nn.Parameter(torch.empty(attn_in, attn_out))
        self.mlp_shortcut_Q = nn.Parameter(torch.empty(mlp_in, mlp_out))

        self.attn_input_scale = stock_rmsn_scale(attn_in, orig_hidden)
        self.mlp_input_scale = stock_rmsn_scale(mlp_in, orig_hidden)
        self.mlp_norm_eps = stock_rmsn_eps(mlp_in, orig_hidden, eps)
        self.out_norm_eps = stock_rmsn_eps(mlp_out, orig_hidden, eps)
        self.register_buffer("mlp_norm_weight", torch.ones(mlp_in), persistent=False)
        self.register_buffer("out_norm_weight", torch.ones(mlp_out), persistent=False)
        self.overlap = current_platform.device_type == "cuda"

    def enable_npu_fast_linear(self) -> None:
        self.mlp.enable_npu_fast_linear()

    def _run_token_mixer(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.layer_type == "linear_attention":
            return self.linear_attn(hidden_states=hidden_states)
        return self.self_attn(positions=positions, hidden_states=hidden_states)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self._run_token_mixer(positions, hidden_states)
        hidden_states = residual_project(residual, self.attn_shortcut_Q, hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual_project(residual, self.mlp_shortcut_Q, hidden_states)
        return hidden_states

    def forward_stock_norm(
        self,
        positions: torch.Tensor,
        normed: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rotated = self._rotate(
            residual, self.attn_shortcut_Q, positions, normed, is_attn=True
        )
        hidden_states, residual = fused_add_rms_norm(
            self._block_out, rotated, self.mlp_norm_weight, self.mlp_norm_eps
        )
        rotated = self._rotate(
            residual, self.mlp_shortcut_Q, positions, hidden_states, is_attn=False
        )
        hidden_states, residual = fused_add_rms_norm(
            self._block_out, rotated, self.out_norm_weight, self.out_norm_eps
        )
        return hidden_states, residual

    def _rotate(
        self,
        residual: torch.Tensor,
        shortcut_q: torch.Tensor,
        positions: torch.Tensor,
        block_in: torch.Tensor,
        *,
        is_attn: bool,
    ) -> torch.Tensor:
        if self.overlap:
            main, side = torch.cuda.current_stream(), cuda_side_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                rotated = torch.matmul(residual, shortcut_q)
            residual.record_stream(side)
            self._block_out = (
                self._run_token_mixer(positions, block_in)
                if is_attn
                else self.mlp(block_in)
            )
            main.wait_stream(side)
            rotated.record_stream(main)
            return rotated
        rotated = (
            torch.mm(residual, shortcut_q)
            if residual.ndim == 2
            else torch.matmul(residual, shortcut_q)
        )
        self._block_out = (
            self._run_token_mixer(positions, block_in)
            if is_attn
            else self.mlp(block_in)
        )
        return rotated


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class SliceGPTQwen3_5Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        sc = config.slicing_config
        self.config = config
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, sc["embedding_dim"])
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: SliceGPTQwen3_5DecoderLayer(
                vllm_config=vllm_config,
                layer_type=config.layer_types[extract_layer_index(prefix)],
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        orig_hidden = config.slicegpt_artifact["original_hidden_size"]
        self.norm = SliceGPTRMSN(orig_hidden, eps=config.rms_norm_eps)

        self.stock_norm = (
            current_platform.device_type in ("cuda", "npu")
            and os.environ.get("SLICEGPT_EAGER_NORM") != "1"
        )
        emb = sc["embedding_dim"]
        self.input_norm_eps = stock_rmsn_eps(emb, orig_hidden, config.rms_norm_eps)
        self.final_scale = stock_rmsn_scale(sc["final_norm_dim"], orig_hidden)
        self.register_buffer("input_norm_weight", torch.ones(emb), persistent=False)
        self._npu_need_prepare = current_platform.device_type == "npu"

    def _prepare_npu_fast_path(self) -> None:
        self._npu_need_prepare = False
        if os.environ.get("SLICEGPT_NPU_FAST_LINEAR") != "0":
            for layer in self.layers:
                layer.enable_npu_fast_linear()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._npu_need_prepare:
            self._prepare_npu_fast_path()
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        if self.stock_norm:
            residual = hidden_states
            hidden_states = rms_norm(
                residual, self.input_norm_weight, self.input_norm_eps
            )
            for layer in self.layers:
                hidden_states, residual = layer.forward_stock_norm(
                    positions, hidden_states, residual
                )
            return hidden_states
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states)
        return self.norm(hidden_states)


class SliceGPTQwen3_5ForCausalLM(
    nn.Module,
    HasInnerState,
    IsHybrid,
    SupportsMRoPE,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        check_execution_config(vllm_config)
        check_backend(current_platform.device_type)
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                "SliceGPTQwen3_5ForCausalLM does not support pipeline parallelism. "
                "Use pipeline_parallel_size=1."
            )
        config = vllm_config.model_config.hf_text_config
        self._artifact_config = config.to_dict()
        validate_config(self._artifact_config)
        sc = config.slicing_config
        self.config = config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config

        self.model = SliceGPTQwen3_5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            sc["final_norm_dim"],
            quant_config=None,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise ValueError(
                "SliceGPTQwen3_5ForCausalLM does not support pipeline "
                "intermediate_tensors. Use pipeline_parallel_size=1."
            )
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            (".qkv_proj.weight", ".q_proj.weight", "q"),
            (".qkv_proj.weight", ".k_proj.weight", "k"),
            (".qkv_proj.weight", ".v_proj.weight", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
            (".in_proj_qkvz.weight", ".in_proj_z.weight", 3),
            (".in_proj_ba.weight", ".in_proj_b.weight", 0),
            (".in_proj_ba.weight", ".in_proj_a.weight", 1),
        ]
        key_dim = self.config.linear_num_key_heads * self.config.linear_key_head_dim
        val_dim = self.config.linear_num_value_heads * self.config.linear_value_head_dim

        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, w in checked_weights(self._artifact_config, weights):
            if "rotary_emb.inv_freq" in name:
                continue
            if ".in_proj_qkv.weight" in name:
                mapped = name.replace(".in_proj_qkv.weight", ".in_proj_qkvz.weight")
                param = params_dict[mapped]
                q_w, k_w, v_w = w.split([key_dim, key_dim, val_dim], dim=0)
                param.weight_loader(param, q_w, 0)
                param.weight_loader(param, k_w, 1)
                param.weight_loader(param, v_w, 2)
                loaded.add(mapped)
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, w, shard_id)
                loaded.add(mapped)
                break
            else:
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, w)
                loaded.add(name)
        if self.model.stock_norm:
            self._fold_norm_scales()
        return loaded

    @torch.no_grad()
    def _fold_norm_scales(self) -> None:
        """Fold sqrt(D / d) of each unit-weight norm into the linear layers it feeds."""
        if getattr(self, "_norm_scales_folded", False):
            raise RuntimeError("SliceGPT norm scales are already folded")
        for layer in self.model.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.in_proj_qkvz.weight.mul_(layer.attn_input_scale)
                layer.linear_attn.in_proj_ba.weight.mul_(layer.attn_input_scale)
            else:
                layer.self_attn.qkv_proj.weight.mul_(layer.attn_input_scale)
            layer.mlp.gate_up_proj.weight.mul_(layer.mlp_input_scale)
        if self.model.final_scale != 1.0:
            if self.config.tie_word_embeddings:
                raise ValueError("Cannot fold the final norm scale into tied lm_head")
            self.lm_head.weight.mul_(self.model.final_scale)
        self._norm_scales_folded = True
