"""Run SliceGPT serving acceptance gates (1, 2, 5, 6) on a candidate host.

This script exercises the real vLLM serving host and Extension Manager without
mutating the user's default Manager configuration. It does not fabricate ECPA
observer evidence (`runtime_effective` remains null).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

BUNDLE_ID = "org.vllm-hust.slicegpt"
SLICEGPT_ARCHS = (
    "SliceGPTQwen2ForCausalLM",
    "SliceGPTLlamaForCausalLM",
    "SliceGPTQwen3_5ForCausalLM",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _base_env(config_path: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"VLLM_PLUGINS", "VLLMHUST_EXT_ENABLED_BUNDLES"}
    }
    env["VLLM_HUST_EXT_CONFIG"] = str(config_path)
    env.pop("VLLM_HUST_EXT_EVIDENCE_PATH", None)
    return env


def _run_manager(
    ext_cli: Path, env: dict[str, str], *args: str, expect_ok: bool = True
) -> str:
    cmd = [sys.executable, str(ext_cli), *args]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if (res.returncode == 0) != expect_ok:
        raise RuntimeError(
            f"Manager command {' '.join(args)} exited {res.returncode} "
            f"(expected ok={expect_ok}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def _run_dense_native_probe(
    dense_model: Path,
    env: dict[str, str],
    gpu_mem: float,
    dtype: str,
    expect_ascend_plugin: bool,
) -> dict:
    """Start a fresh process with the dense model and verify no SliceGPT injection."""
    code = r"""
import json, os, sys
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.plugins import load_general_plugins

load_general_plugins()
archs = set(ModelRegistry.get_supported_archs())
slicegpt_archs = sorted(
    archs.intersection(
        {
            "SliceGPTQwen2ForCausalLM",
            "SliceGPTLlamaForCausalLM",
            "SliceGPTQwen3_5ForCausalLM",
        }
    )
)
slicegpt_model_mods = sorted(m for m in sys.modules if m.startswith("vllm_hust_slicegpt.models"))
if slicegpt_archs:
    raise AssertionError(f"Unexpected SliceGPT registration while disabled: {slicegpt_archs}")
if slicegpt_model_mods:
    raise AssertionError(f"Unexpected SliceGPT model imports while disabled: {slicegpt_model_mods}")

llm = LLM(
    model=sys.argv[1],
    skip_tokenizer_init=False,
    enforce_eager=True,
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    max_model_len=128,
    max_num_seqs=2,
    gpu_memory_utilization=float(sys.argv[2]),
    dtype=sys.argv[3],
)
outputs = llm.generate(
    [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [3, 2, 1]}],
    SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
)
tokens = [list(r.outputs[0].token_ids) for r in outputs]
if len(tokens) != 2 or any(len(row) != 8 for row in tokens):
    raise RuntimeError(f"Unexpected dense generation output: {tokens}")

ascend_loaded = any(m == "vllm_ascend" or m.startswith("vllm_ascend.") for m in sys.modules)
if sys.argv[4] == "1" and not ascend_loaded:
    raise AssertionError("Expected vllm_ascend plugin to remain active on NPU host")

print("GATE_JSON:" + json.dumps({
    "result": "passed",
    "slicegpt_archs_registered": slicegpt_archs,
    "slicegpt_model_modules_imported": slicegpt_model_mods,
    "ascend_plugin_loaded": ascend_loaded,
    "generated_token_ids": tokens,
}))
"""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(dense_model.resolve()),
            str(gpu_mem),
            dtype,
            "1" if expect_ascend_plugin else "0",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Dense native probe failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("GATE_JSON:"):
            return json.loads(line[len("GATE_JSON:") :])
    raise RuntimeError(f"Missing GATE_JSON marker in stdout:\n{res.stdout[-1000:]}")


def _run_sliced_smoke(
    ext_cli: Path,
    sliced_model: Path,
    env: dict[str, str],
    gpu_mem: float,
) -> dict:
    """Gate 2: enable and run real generation on the sliced artifact via Manager."""
    with tempfile.TemporaryDirectory(prefix="slicegpt-gate2-") as tmp:
        out_path = Path(tmp) / "smoke.json"
        code = r"""
import importlib.metadata, json, os, platform, sys
from pathlib import Path
from vllm_hust_slicegpt.artifact import validate_directory
from vllm_hust_slicegpt.plugin import BUNDLE_ID, ENABLED_BUNDLES_ENV

if BUNDLE_ID not in os.getenv(ENABLED_BUNDLES_ENV, "").split(","):
    raise RuntimeError("SliceGPT bundle is not enabled in launch environment")
model_dir = Path(sys.argv[1])
config = validate_directory(model_dir)
from vllm import LLM, ModelRegistry, SamplingParams

llm = LLM(
    model=str(model_dir.resolve()),
    skip_tokenizer_init=True,
    enforce_eager=True,
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    max_model_len=128,
    max_num_seqs=2,
    gpu_memory_utilization=float(sys.argv[2]),
)
archs = set(ModelRegistry.get_supported_archs())
if config["architectures"][0] not in archs:
    raise AssertionError("SliceGPT architecture was not registered")
outputs = llm.generate(
    [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [3, 2, 1]}],
    SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
)
tokens = [list(r.outputs[0].token_ids) for r in outputs]
if len(tokens) != 2 or any(len(row) != 8 for row in tokens):
    raise RuntimeError(f"Unexpected sliced generation output: {tokens}")
record = {
    "result": "passed",
    "runtime_effective": None,
    "requested_architecture": config["architectures"],
    "torch_dtype": config.get("torch_dtype"),
    "generated_token_ids": tokens,
}
Path(sys.argv[3]).write_text(json.dumps(record, indent=2))
"""
        cmd = [
            sys.executable,
            str(ext_cli),
            "run",
            "--",
            sys.executable,
            "-c",
            code,
            str(sliced_model.resolve()),
            str(gpu_mem),
            str(out_path),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Gate 2 sliced smoke failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
            )
        return json.loads(out_path.read_text())


def _run_gate6_rejections(
    ext_cli: Path,
    sliced_model: Path,
    env: dict[str, str],
    gpu_mem: float,
) -> dict:
    """Gate 6: verify every documented rejection boundary on the real host."""
    code = r"""
import copy, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from safetensors.numpy import save_file

from vllm_hust_slicegpt.artifact import ArtifactError, seal_directory, validate_config, validate_directory
from vllm_hust_slicegpt.compatibility import check_execution_config, check_host_version

results = {}
sliced_dir = Path(sys.argv[1])
base_cfg = json.loads((sliced_dir / "config.json").read_text())

# 6a. Future artifact version
future_cfg = copy.deepcopy(base_cfg)
future_cfg["slicegpt_artifact"]["schema_version"] = "slicegpt-artifact/99"
try:
    validate_config(future_cfg)
    raise AssertionError("future schema_version was not rejected")
except ArtifactError as exc:
    results["future_artifact_version"] = {"rejected": True, "error": str(exc)}

# 6b. Unsupported host version
for label, bad_ver in [
    ("unsupported_host_public_version", "0.28.0"),
    ("unsupported_host_commit", "0.29.1.post1.dev298+g000000000"),
    ("dirty_host_build", "0.29.1.post1.dev298+g3e67bc6b5.dirty"),
]:
    try:
        check_host_version(bad_ver)
        raise AssertionError(f"{label} was not rejected")
    except RuntimeError as exc:
        results[label] = {"rejected": True, "error": str(exc)}

# 6c. Execution config rejections (TP>1, PP>1, non-eager, quantization)
def _cfg(tp=1, pp=1, eager=True, quant=None):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp),
        model_config=SimpleNamespace(enforce_eager=eager),
        quant_config=quant,
    )

for label, cfg_obj in [
    ("tp_gt_1", _cfg(tp=2)),
    ("pp_gt_1", _cfg(pp=2)),
    ("non_eager_graph_mode", _cfg(eager=False)),
    ("quantization_mode", _cfg(quant=object())),
]:
    try:
        check_execution_config(cfg_obj)
        raise AssertionError(f"{label} was not rejected")
    except ValueError as exc:
        results[label] = {"rejected": True, "error": str(exc)}

# 6d. Corrupt checkpoint (flipped byte in model.safetensors)
with tempfile.TemporaryDirectory(prefix="slicegpt-corrupt-") as tmp:
    d = Path(tmp) / "tiny"
    d.mkdir()
    tiny_cfg = {
        "architectures": ["SliceGPTQwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 6,
        "head_dim": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "intermediate_size": 8,
        "vocab_size": 16,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "torch_dtype": "float16",
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "slicing_config": {
            "embedding_dim": 6,
            "final_norm_dim": 6,
            "attn_head_dim": 4,
            "attention_input_dims": [6],
            "attention_output_dims": [6],
            "mlp_input_dims": [6],
            "mlp_output_dims": [6],
        },
        "slicegpt_artifact": {
            "schema_version": "slicegpt-artifact/1",
            "producer": {"name": "test", "version": "0.1", "legacy_source_commit": "rev"},
            "base_model": {"id": "synth", "revision": "rev1", "license": "apache-2.0"},
            "original_hidden_size": 8,
            "calibration": {"status": "synthetic"},
            "weights": {"model.safetensors": "0" * 64},
        },
    }
    shapes = validate_config(tiny_cfg)
    arrays = {k: np.ones(s, dtype=np.float16) for k, s in shapes.items()}
    save_file(arrays, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps(tiny_cfg))
    seal_directory(
        d,
        original_hidden_size=8,
        base_model_id="synth",
        base_revision="rev1",
        model_license="apache-2.0",
        calibration={"status": "synthetic"},
    )
    validate_directory(d)
    p = d / "model.safetensors"
    with p.open("r+b") as f:
        f.seek(-1, 2)
        b = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([b[0] ^ 1]))
    try:
        validate_directory(d)
        raise AssertionError("corrupt checkpoint was not rejected")
    except ArtifactError as exc:
        results["corrupt_checkpoint_sha256"] = {"rejected": True, "error": str(exc)}

# 6e. Duplicate architecture ownership on real vllm.ModelRegistry
from vllm import ModelRegistry
import vllm_hust_slicegpt.plugin as slicegpt_plugin

ModelRegistry.register_model("SliceGPTQwen2ForCausalLM", "dummy.module:DummyModel")
slicegpt_plugin._registered_with = None
try:
    slicegpt_plugin.register()
    raise AssertionError("duplicate architecture ownership was not rejected")
except RuntimeError as exc:
    results["duplicate_architecture_ownership"] = {"rejected": True, "error": str(exc)}

print("GATE6_JSON:" + json.dumps(results))
"""
    cmd = [
        sys.executable,
        str(ext_cli),
        "run",
        "--",
        sys.executable,
        "-c",
        code,
        str(sliced_model.resolve()),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Gate 6 unit/registry rejections failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    results = None
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("GATE6_JSON:"):
            results = json.loads(line[len("GATE6_JSON:") :])
            break
    if results is None:
        raise RuntimeError(f"Missing GATE6_JSON marker:\n{res.stdout[-1000:]}")

    # 6f. Live host rejection of non-eager mode (enforce_eager=False) via real LLM()
    live_code = r"""
import sys
from vllm import LLM
LLM(
    model=sys.argv[1],
    skip_tokenizer_init=True,
    enforce_eager=False,
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    max_model_len=128,
    max_num_seqs=2,
    gpu_memory_utilization=float(sys.argv[2]),
)
"""
    live_res = subprocess.run(
        [
            sys.executable,
            str(ext_cli),
            "run",
            "--",
            sys.executable,
            "-c",
            live_code,
            str(sliced_model.resolve()),
            str(gpu_mem),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    combined = live_res.stdout + "\n" + live_res.stderr
    if live_res.returncode == 0 or "enforce_eager=True" not in combined:
        raise RuntimeError(
            f"Live non-eager rejection did not trigger expected ValueError (rc={live_res.returncode}):\n"
            f"{combined[-2000:]}"
        )
    results["live_non_eager_launch"] = {
        "rejected": True,
        "returncode": live_res.returncode,
        "matched_error": "SliceGPT currently requires enforce_eager=True",
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-model", type=Path, required=True)
    parser.add_argument("--sliced-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--dense-dtype", default="float16")
    parser.add_argument("--expect-ascend-plugin", action="store_true")
    parser.add_argument(
        "--allow-uninstall",
        action="store_true",
        help="Also test wheel uninstall + dense restart, then reinstall --wheel-path",
    )
    parser.add_argument("--wheel-path", type=Path, default=None)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output already exists; keep acceptance records immutable")
    if args.allow_uninstall and (
        args.wheel_path is None or not args.wheel_path.is_file()
    ):
        parser.error("--allow-uninstall requires an existing --wheel-path to reinstall")

    ext_cli = Path(sys.executable).parent / "vllm-hust-ext"
    if not ext_cli.is_file():
        parser.error(f"vllm-hust-ext not found alongside {sys.executable}")

    record: dict = {
        "schema": "slicegpt-serving-gates/1",
        "host": platform.node(),
        "python": sys.version.split()[0],
        "vllm": importlib.metadata.version("vllm"),
        "runtime": importlib.metadata.version("vllm-hust-slicegpt"),
        "runtime_effective": None,
        "dense_model": str(args.dense_model),
        "sliced_model": str(args.sliced_model),
        "gates": {},
    }
    try:
        record["vllm_ascend"] = importlib.metadata.version("vllm-ascend")
    except importlib.metadata.PackageNotFoundError:
        record["vllm_ascend"] = None

    with tempfile.TemporaryDirectory(prefix="slicegpt-gates-") as tmp:
        cfg_path = Path(tmp) / "manager.json"
        env = _base_env(cfg_path)

        # Gate 1: wheel installed, disabled -> dense native path
        print("[Gate 1] Disable bundle and run dense native probe...", flush=True)
        _run_manager(ext_cli, env, "extension", "disable", BUNDLE_ID)
        disabled_env = dict(
            env, **json.loads(_run_manager(ext_cli, env, "extension", "env"))
        )
        record["gates"]["gate1_disabled_dense"] = _run_dense_native_probe(
            args.dense_model,
            disabled_env,
            args.gpu_memory_utilization,
            args.dense_dtype,
            args.expect_ascend_plugin,
        )

        # Gate 2: enable -> sliced serving smoke
        print("[Gate 2] Enable bundle and run sliced serving smoke...", flush=True)
        _run_manager(ext_cli, env, "extension", "enable", BUNDLE_ID)
        record["gates"]["gate2_enabled_sliced_smoke"] = _run_sliced_smoke(
            ext_cli, args.sliced_model, env, args.gpu_memory_utilization
        )

        # Gate 6: rejections while enabled
        print("[Gate 6] Verify rejection boundaries...", flush=True)
        record["gates"]["gate6_rejections"] = _run_gate6_rejections(
            ext_cli, args.sliced_model, env, args.gpu_memory_utilization
        )

        # Gate 5a: disable -> dense native restart
        print("[Gate 5a] Disable bundle and restart dense native path...", flush=True)
        _run_manager(ext_cli, env, "extension", "disable", BUNDLE_ID)
        disabled_snapshot = cfg_path.read_bytes()
        disabled_env = dict(
            env, **json.loads(_run_manager(ext_cli, env, "extension", "env"))
        )
        record["gates"]["gate5a_disable_dense"] = _run_dense_native_probe(
            args.dense_model,
            disabled_env,
            args.gpu_memory_utilization,
            args.dense_dtype,
            args.expect_ascend_plugin,
        )

        # Gate 5b: enable -> configuration rollback -> dense native restart
        print(
            "[Gate 5b] Enable then rollback config snapshot and restart dense...",
            flush=True,
        )
        _run_manager(ext_cli, env, "extension", "enable", BUNDLE_ID)
        cfg_path.write_bytes(disabled_snapshot)
        rollback_status = json.loads(
            _run_manager(ext_cli, env, "extension", "status", BUNDLE_ID)
        )
        if "enabled" in rollback_status.get("states", []):
            raise RuntimeError(
                f"Config rollback did not disable bundle: {rollback_status}"
            )
        rollback_env = dict(
            env, **json.loads(_run_manager(ext_cli, env, "extension", "env"))
        )
        record["gates"]["gate5b_config_rollback_dense"] = _run_dense_native_probe(
            args.dense_model,
            rollback_env,
            args.gpu_memory_utilization,
            args.dense_dtype,
            args.expect_ascend_plugin,
        )

        # Gate 5c: disable -> forget -> dense native restart (also confirm enabled forget is refused)
        print(
            "[Gate 5c] Verify forget requires disable, then forget and restart dense...",
            flush=True,
        )
        _run_manager(ext_cli, env, "extension", "enable", BUNDLE_ID)
        _run_manager(ext_cli, env, "extension", "forget", BUNDLE_ID, expect_ok=False)
        _run_manager(ext_cli, env, "extension", "disable", BUNDLE_ID)
        _run_manager(ext_cli, env, "extension", "forget", BUNDLE_ID)
        if BUNDLE_ID in json.loads(cfg_path.read_text()).get("extensions", {}):
            raise RuntimeError("extension forget did not remove bundle from config")
        forget_env = dict(
            env, **json.loads(_run_manager(ext_cli, env, "extension", "env"))
        )
        record["gates"]["gate5c_forget_dense"] = _run_dense_native_probe(
            args.dense_model,
            forget_env,
            args.gpu_memory_utilization,
            args.dense_dtype,
            args.expect_ascend_plugin,
        )

        # Gate 5d: wheel uninstall -> dense native restart -> reinstall
        if args.allow_uninstall:
            print(
                "[Gate 5d] Uninstall wheel, restart dense, then reinstall...",
                flush=True,
            )
            wheel_sha = _sha256(args.wheel_path)
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "uninstall",
                        "-y",
                        "vllm-hust-slicegpt",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                listed = json.loads(
                    _run_manager(ext_cli, env, "extension", "list", "--json")
                )
                if any(item.get("extension_id") == BUNDLE_ID for item in listed):
                    raise RuntimeError(f"Bundle still listed after uninstall: {listed}")
                uninstalled_env = dict(
                    env, **json.loads(_run_manager(ext_cli, env, "extension", "env"))
                )
                probe = _run_dense_native_probe(
                    args.dense_model,
                    uninstalled_env,
                    args.gpu_memory_utilization,
                    args.dense_dtype,
                    args.expect_ascend_plugin,
                )
                probe["wheel_reinstall_sha256"] = wheel_sha
                record["gates"]["gate5d_uninstall_dense"] = probe
            finally:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--no-deps",
                        "--force-reinstall",
                        str(args.wheel_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )

    record["result"] = "passed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(f"ALL GATES PASSED -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
