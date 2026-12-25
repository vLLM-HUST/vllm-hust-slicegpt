"""Unit tests for Qwen3.5/3.6/3.8 SliceGPT artifact validation, toolkit, and invariance."""

import copy
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file
from vllm_hust_slicegpt.artifact import (
    SCHEMA,
    ArtifactError,
    checked_weights,
    seal_directory,
    validate_config,
    validate_directory,
)


def _qwen3_5_config(*, dims=(24, 28), dtype="bfloat16"):
    d0, d1 = dims
    return {
        "architectures": ["SliceGPTQwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": d0,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 64,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "torch_dtype": dtype,
        "dtype": dtype,
        "attn_output_gate": True,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "slicing_config": {
            "embedding_dim": d0,
            "final_norm_dim": d1,
            "attn_head_dim": 16,
            "attention_input_dims": [d0, d1],
            "attention_output_dims": [d0, d1],
            "mlp_input_dims": [d0, d1],
            "mlp_output_dims": [d1, d1],
        },
        "slicegpt_artifact": {
            "schema_version": SCHEMA,
            "producer": {
                "name": "vllm-hust-slicegpt",
                "version": "0.1.0a1",
                "legacy_source_commit": "19b61cb8b95c9e9c2feb3dfab49cb5bc8f2623ee",
            },
            "base_model": {
                "id": "Qwen/Qwen3.8-27B",
                "revision": "deadbeef1234",
                "license": "apache-2.0",
            },
            "original_hidden_size": 32,
            "calibration": {"dataset": "synthetic"},
            "weights": {"model.safetensors": "0" * 64},
        },
    }


def test_qwen3_5_validate_config_decoupled_head_dim_and_hybrid_shapes():
    cfg = _qwen3_5_config(dims=(24, 28), dtype="float32")
    # Note: 4 heads * 16 head_dim = 64 != original_hidden_size (32), valid for qwen3_5_text.
    shapes = validate_config(cfg)
    assert shapes["model.embed_tokens.weight"] == (64, 24)
    assert shapes["lm_head.weight"] == (64, 28)
    assert shapes["model.layers.0.linear_attn.in_proj_qkv.weight"] == (64, 24)
    assert shapes["model.layers.0.linear_attn.in_proj_z.weight"] == (32, 24)
    assert shapes["model.layers.0.linear_attn.in_proj_b.weight"] == (4, 24)
    assert shapes["model.layers.0.linear_attn.in_proj_a.weight"] == (4, 24)
    assert shapes["model.layers.0.linear_attn.conv1d.weight"] == (64, 1, 4)
    assert shapes["model.layers.0.linear_attn.out_proj.weight"] == (24, 32)
    assert shapes["model.layers.0.mlp_shortcut_Q"] == (24, 28)
    # Layer 1 full_attention with attn_output_gate=True -> q_proj is 2 * 4 * 16 = 128
    assert shapes["model.layers.1.self_attn.q_proj.weight"] == (128, 28)
    assert shapes["model.layers.1.self_attn.q_norm.weight"] == (16,)
    assert shapes["model.layers.1.self_attn.k_norm.weight"] == (16,)
    assert shapes["model.layers.1.self_attn.o_proj.weight"] == (28, 64)
    assert len(
        list(checked_weights(cfg, ((k, np.empty(v)) for k, v in shapes.items())))
    ) == len(shapes)


def test_qwen3_5_rejects_invalid_layer_types_and_bias():
    bad = copy.deepcopy(_qwen3_5_config())
    bad["layer_types"] = ["linear_attention"]
    with pytest.raises(ArtifactError, match="layer_types"):
        validate_config(bad)

    bad2 = copy.deepcopy(_qwen3_5_config())
    bad2["attention_bias"] = True
    with pytest.raises(ArtifactError, match="bias"):
        validate_config(bad2)


def test_qwen3_5_sharded_seal_and_fp32_gdn_state_dtypes(tmp_path):
    cfg = _qwen3_5_config(dims=(24, 28), dtype="float16")
    shapes = validate_config(cfg)
    items = list(shapes.items())
    mid = len(items) // 2
    shard1 = {}
    shard2 = {}
    weight_map = {}
    for idx, (name, shape) in enumerate(items):
        # Allow fp32 A_log/dt_bias/norm.weight inside a float16 artifact
        arr_dtype = (
            np.float32
            if name.endswith((".linear_attn.A_log", ".linear_attn.norm.weight"))
            else np.float16
        )
        tensor = np.zeros(shape, dtype=arr_dtype)
        if idx < mid:
            shard1[name] = tensor
            weight_map[name] = "model-00001-of-00002.safetensors"
        else:
            shard2[name] = tensor
            weight_map[name] = "model-00002-of-00002.safetensors"

    out_dir = tmp_path / "sharded-qwen35"
    out_dir.mkdir()
    cfg_unsealed = copy.deepcopy(cfg)
    cfg_unsealed.pop("slicegpt_artifact")
    (out_dir / "config.json").write_text(json.dumps(cfg_unsealed))
    save_file(shard1, str(out_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(out_dir / "model-00002-of-00002.safetensors"))
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    seal_directory(
        out_dir,
        original_hidden_size=32,
        base_model_id="Qwen/Qwen3.8-27B",
        base_revision="deadbeef1234",
        model_license="apache-2.0",
        calibration={"dataset": "synthetic"},
    )
    validated = validate_directory(out_dir, verify_hash=True)
    assert len(validated["slicegpt_artifact"]["weights"]) == 2

    # Corrupt index weight_map -> must fail
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}})
    )
    with pytest.raises(ArtifactError, match="weight_map"):
        validate_directory(out_dir, verify_hash=False)


def test_qwen3_5_build_layer_dims_and_cli_help():
    from slicegpt_toolkit.qwen3_5 import build_layer_dims

    sc = build_layer_dims(
        5120,
        ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        sparsity=0.20,
        linear_sparsity=0.25,
        full_sparsity=0.125,
        protect_first=1,
        round_interval=64,
    )
    assert sc["embedding_dim"] == 5120
    assert sc["attention_input_dims"] == [5120, 3840, 3840, 4480]
    assert sc["mlp_output_dims"] == [3840, 3840, 4480, 4480]
    assert sc["final_norm_dim"] == 4480

    # CLI --help must work even on transformers 4.41.0 (lazy imports)
    proc = subprocess.run(
        [sys.executable, "-m", "slicegpt_toolkit.qwen3_5", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_qwen3_5_zero_slice_invariance_and_export(tmp_path):
    pytest.importorskip("torch")
    import torch

    try:
        from transformers.models.qwen3_5.configuration_qwen3_5 import (
            Qwen3_5TextConfig,
        )
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    except ImportError:
        pytest.skip("Requires transformers with Qwen3_5 support (>=4.57 / 5.x)")

    from slicegpt_toolkit.qwen3_5 import (
        build_layer_dims,
        export_qwen3_5_artifact,
        rotate_and_slice_qwen3_5,
    )

    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        attn_output_gate=True,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        use_cache=False,
    )
    cfg._attn_implementation = "eager"
    model = Qwen3_5ForCausalLM(cfg).eval()
    tokens = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        ref = model(tokens).logits.clone()

    sc0 = build_layer_dims(32, cfg.layer_types, sparsity=0.0, round_interval=4)
    batches = [{"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}]
    orig_h = rotate_and_slice_qwen3_5(model, batches, sc0, device="cpu", verbose=False)
    with torch.no_grad():
        rot = model(tokens).logits.clone()
    assert (ref - rot).abs().max().item() < 1e-4

    out = export_qwen3_5_artifact(
        model,
        original_hidden_size=orig_h,
        slicing_config=sc0,
        out_dir=tmp_path / "qwen35-v1",
        base_model_dir=None,
        base_model_id="test/qwen35-tiny",
        base_revision="seed-42",
        model_license="apache-2.0",
        calibration={"dataset": "synthetic"},
        max_shard_bytes=20_000,
    )
    validated = validate_directory(out, verify_hash=True)
    assert validated["architectures"] == ["SliceGPTQwen3_5ForCausalLM"]
    assert len(validated["slicegpt_artifact"]["weights"]) > 1
