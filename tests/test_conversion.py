import json
import subprocess
import sys

import pytest
from conftest import model_config
from vllm_hust_slicegpt.artifact import validate_config, validate_directory


def _write_fixture(tmp_path, family, state, base_dtype="bfloat16"):
    import torch

    config = model_config(family)
    sliced = tmp_path / "sliced"
    sliced.mkdir()
    torch.save(state, sliced / "model.pt")
    sc = config["slicing_config"]
    raw = {
        key.replace("_dims", "_dimensions"): dict(enumerate(sc[key]))
        for key in (
            "attention_input_dims",
            "attention_output_dims",
            "mlp_input_dims",
            "mlp_output_dims",
        )
    }
    raw.update(embedding_dimensions={0: 6}, head_dimension=4)
    (sliced / "model.json").write_text(json.dumps(raw))
    base = tmp_path / "base"
    base.mkdir()
    config.pop("slicegpt_artifact")
    config.pop("slicing_config")
    config["hidden_size"] = 8
    if base_dtype is None:
        config.pop("torch_dtype", None)
    else:
        config["torch_dtype"] = base_dtype
    (base / "config.json").write_text(json.dumps(config))
    return sliced, base


def _run_converter(family, sliced, base, destination, extra_args=()):
    module = "slicegpt_toolkit.convert_slicegpt_to_vllm" + (
        "_qwen2" if family == "qwen2" else ""
    )
    command = [
        sys.executable,
        "-m",
        module,
        "--sliced-dir",
        str(sliced),
        "--pt-name",
        "model.pt",
        "--base-model-path",
        str(base),
        "--out-dir",
        str(destination),
        "--base-model-id",
        "synthetic",
        "--base-revision",
        "seed-42",
        "--model-license",
        "test-fixture",
        *extra_args,
    ]
    return subprocess.run(command, capture_output=True, text=True)


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize(
    "dtype_name,torch_dtype_attr",
    [
        ("float16", "float16"),
        ("bfloat16", "bfloat16"),
        ("float32", "float32"),
    ],
)
def test_converter_preserves_sliced_dtype_atomically(
    tmp_path, family, dtype_name, torch_dtype_attr
):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    target_dtype = getattr(torch, torch_dtype_attr)
    config = model_config(family)
    state = {
        key: torch.arange(torch.tensor(shape).prod())
        .reshape(shape)
        .float()
        .to(target_dtype)
        for key, shape in validate_config(config).items()
    }
    state["model.norm.weight"] = torch.ones(8, dtype=target_dtype)
    sliced, base = _write_fixture(tmp_path, family, state, base_dtype="float16")
    destination = tmp_path / "out"

    result = _run_converter(family, sliced, base, destination)
    assert result.returncode == 0, result.stderr
    validated = validate_directory(destination)
    assert validated["torch_dtype"] == dtype_name
    assert "dtype" not in validated

    exported = load_file(destination / "model.safetensors")
    assert "model.norm.weight" not in exported
    for key, value in exported.items():
        assert value.dtype == target_dtype
        torch.testing.assert_close(value, state[key])

    assert _run_converter(family, sliced, base, destination).returncode != 0
    state.pop("lm_head.weight")
    torch.save(state, sliced / "model.pt")
    assert _run_converter(family, sliced, base, tmp_path / "invalid").returncode != 0
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize(
    "cli_dtype,expected_name,torch_dtype_attr",
    [
        ("bf16", "bfloat16", "bfloat16"),
        ("fp16", "float16", "float16"),
        ("fp32", "float32", "float32"),
    ],
)
def test_converter_explicit_dtype_override(
    tmp_path, family, cli_dtype, expected_name, torch_dtype_attr
):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    target_dtype = getattr(torch, torch_dtype_attr)
    config = model_config(family)
    state = {
        key: torch.arange(torch.tensor(shape).prod()).reshape(shape).float()
        for key, shape in validate_config(config).items()
    }
    sliced, base = _write_fixture(tmp_path, family, state, base_dtype="float16")
    base_cfg = json.loads((base / "config.json").read_text())
    base_cfg["dtype"] = "float16"
    (base / "config.json").write_text(json.dumps(base_cfg))
    destination = tmp_path / "out"

    result = _run_converter(
        family, sliced, base, destination, extra_args=("--dtype", cli_dtype)
    )
    assert result.returncode == 0, result.stderr
    validated = validate_directory(destination)
    assert validated["torch_dtype"] == expected_name
    assert "dtype" not in validated

    exported = load_file(destination / "model.safetensors")
    for key, value in exported.items():
        assert value.dtype == target_dtype
        torch.testing.assert_close(value, state[key].to(target_dtype))


def test_converter_mixed_dtype_falls_back_to_base_or_errors(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    config = model_config("qwen2")
    shapes = validate_config(config)
    state = {
        key: torch.arange(torch.tensor(shape).prod()).reshape(shape).bfloat16()
        for key, shape in shapes.items()
    }
    state["lm_head.weight"] = state["lm_head.weight"].float()
    sliced, base = _write_fixture(tmp_path, "qwen2", state, base_dtype="bfloat16")

    destination = tmp_path / "out_bf16"
    result = _run_converter("qwen2", sliced, base, destination)
    assert result.returncode == 0, result.stderr
    validated = validate_directory(destination)
    assert validated["torch_dtype"] == "bfloat16"
    exported = load_file(destination / "model.safetensors")
    assert all(tensor.dtype == torch.bfloat16 for tensor in exported.values())

    base_cfg = json.loads((base / "config.json").read_text())
    base_cfg.pop("torch_dtype", None)
    (base / "config.json").write_text(json.dumps(base_cfg))
    failed = _run_converter("qwen2", sliced, base, tmp_path / "out_fail")
    assert failed.returncode != 0
    assert "Cannot infer" in failed.stderr
    assert not (tmp_path / "out_fail").exists()


def test_toolkit_rmsn_upcasts_bfloat16_to_float32():
    torch = pytest.importorskip("torch")
    from slicegpt.modules import RMSN

    torch.manual_seed(0)
    x = (torch.randn(4, 5120) * 10.0).to(torch.bfloat16)
    rmsn = RMSN(mean_dim=5120, eps=1e-6)
    actual = rmsn(x)
    x_fp32 = x.to(torch.float32)
    expected = (
        x_fp32 * torch.rsqrt(x_fp32.pow(2).sum(-1, keepdim=True) / 5120 + 1e-6)
    ).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
