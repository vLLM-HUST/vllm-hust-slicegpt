"""Versioned artifact validation without importing torch or vLLM."""

import hashlib
import json
import math
from pathlib import Path

from . import __version__

SCHEMA = "slicegpt-artifact/1"
LEGACY_SOURCE_COMMIT = "19b61cb8b95c9e9c2feb3dfab49cb5bc8f2623ee"
ARCHITECTURES = {
    "SliceGPTLlamaForCausalLM": "llama",
    "SliceGPTQwen2ForCausalLM": "qwen2",
    "SliceGPTQwen3_5ForCausalLM": "qwen3_5_text",
}
_QWEN3_5_FP32_ALLOWED_SUFFIXES = (
    ".linear_attn.A_log",
    ".linear_attn.dt_bias",
    ".linear_attn.norm.weight",
)
_DIMS = (
    "attention_input_dims",
    "attention_output_dims",
    "mlp_input_dims",
    "mlp_output_dims",
)
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "merges.txt",
    "vocab.json",
)


class ArtifactError(ValueError):
    pass


def _positive(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ArtifactError(f"{name} must be a positive integer")
    return value


def _nonempty(value, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value.lower() in {"unknown", "main", "latest"}
    ):
        raise ArtifactError(
            f"{name} must be explicit (use a pinned revision, not main/latest)"
        )
    return value


def validate_config(config: dict) -> dict[str, tuple[int, ...]]:
    """Return exact tensor shapes after validating the version and residual graph."""
    meta = config.get("slicegpt_artifact")
    if not isinstance(meta, dict) or meta.get("schema_version") != SCHEMA:
        raise ArtifactError(
            "Missing/unknown SliceGPT artifact version; migrate legacy artifacts explicitly"
        )
    if set(meta) != {
        "schema_version",
        "producer",
        "base_model",
        "original_hidden_size",
        "calibration",
        "weights",
    }:
        raise ArtifactError("Unexpected/missing SliceGPT artifact metadata fields")
    if not isinstance(meta["producer"], dict) or set(meta["producer"]) != {
        "name",
        "version",
        "legacy_source_commit",
    }:
        raise ArtifactError("producer requires name, version and legacy_source_commit")
    for key, value in meta["producer"].items():
        _nonempty(value, f"producer.{key}")
    base = meta["base_model"]
    if not isinstance(base, dict) or set(base) != {"id", "revision", "license"}:
        raise ArtifactError("base_model requires id, revision and license")
    for key, value in base.items():
        _nonempty(value, f"base_model.{key}")
    if not isinstance(meta["calibration"], dict):
        raise ArtifactError(
            "calibration must be a record (legacy details may be explicitly unavailable)"
        )
    weights = meta["weights"]
    if not isinstance(weights, dict) or not weights:
        raise ArtifactError("weights must map safetensors filenames to SHA-256 digests")
    weight_names = set(weights)
    if weight_names != {"model.safetensors"}:
        if any(
            not isinstance(name, str)
            or "/" in name
            or "\\" in name
            or not name.endswith(".safetensors")
            for name in weight_names
        ):
            raise ArtifactError(
                "Artifact v1 weights must be model.safetensors or root-level .safetensors shards"
            )
        if config.get("model_type") in {"llama", "qwen2"}:
            raise ArtifactError("Artifact v1 requires exactly model.safetensors")
    for name, digest in weights.items():
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ArtifactError(f"weights[{name!r}] requires a SHA-256 digest")
    architectures = config.get("architectures")
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or architectures[0] not in ARCHITECTURES
    ):
        raise ArtifactError("Unsupported SliceGPT architecture")
    family = ARCHITECTURES[architectures[0]]
    if config.get("model_type") != family or config.get("auto_map"):
        raise ArtifactError(
            "Use the canonical llama/qwen2/qwen3_5_text config without auto_map"
        )
    if (
        config.get("quantization_config") is not None
        or config.get("tie_word_embeddings") is not False
    ):
        raise ArtifactError("Artifact v1 requires unquantized, untied weights")
    dtype = config.get("torch_dtype", config.get("dtype"))
    if dtype not in {"float16", "bfloat16", "float32"}:
        raise ArtifactError("Unsupported artifact dtype")
    if config.get("hidden_act") != "silu" or config.get("use_sliding_window", False):
        raise ArtifactError("Artifact v1 requires silu and full attention")
    if family == "llama" and (
        config.get("attention_bias", False) or config.get("mlp_bias", False)
    ):
        raise ArtifactError("Llama attention/MLP bias is unsupported")
    if family == "qwen3_5_text" and (
        config.get("attention_bias", False) or config.get("mlp_bias", False)
    ):
        raise ArtifactError("Qwen3.5 attention/MLP bias is unsupported")
    eps = config.get("rms_norm_eps")
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ArtifactError("rms_norm_eps must be finite and positive")
    layers = _positive(config.get("num_hidden_layers"), "num_hidden_layers")
    heads = _positive(config.get("num_attention_heads"), "num_attention_heads")
    kv_heads = _positive(
        config.get("num_key_value_heads", heads), "num_key_value_heads"
    )
    if heads % kv_heads:
        raise ArtifactError("Query heads must be divisible by KV heads")
    vocab = _positive(config.get("vocab_size"), "vocab_size")
    intermediate = _positive(config.get("intermediate_size"), "intermediate_size")
    original = _positive(meta["original_hidden_size"], "original_hidden_size")
    sc = config.get("slicing_config")
    if not isinstance(sc, dict) or set(sc) != set(_DIMS) | {
        "embedding_dim",
        "final_norm_dim",
        "attn_head_dim",
    }:
        raise ArtifactError("Unexpected/missing slicing_config fields")
    for key in _DIMS:
        if not isinstance(sc[key], list) or len(sc[key]) != layers:
            raise ArtifactError(f"{key} must describe all {layers} layers")
        for dim in sc[key]:
            if _positive(dim, key) > original:
                raise ArtifactError(f"{key} exceeds original_hidden_size")
    embedding = _positive(sc["embedding_dim"], "embedding_dim")
    final = _positive(sc["final_norm_dim"], "final_norm_dim")
    head_dim = _positive(sc["attn_head_dim"], "attn_head_dim")
    if head_dim % 2:
        raise ArtifactError("attn_head_dim must be an even positive integer")
    if family != "qwen3_5_text" and original != heads * head_dim:
        raise ArtifactError(
            "Original width and unchanged attention head dimensions disagree"
        )
    if config.get("hidden_size") != embedding or config.get("head_dim") != head_dim:
        raise ArtifactError("HF hidden_size/head_dim disagree with slicing_config")
    if embedding != sc["attention_input_dims"][0] or final != sc["mlp_output_dims"][-1]:
        raise ArtifactError("Embedding/final residual dimensions are disconnected")
    shapes = {
        "model.embed_tokens.weight": (vocab, embedding),
        "lm_head.weight": (vocab, final),
    }
    if family == "qwen3_5_text":
        layer_types = config.get("layer_types")
        if (
            not isinstance(layer_types, list)
            or len(layer_types) != layers
            or any(
                lt not in {"linear_attention", "full_attention"} for lt in layer_types
            )
        ):
            raise ArtifactError(
                "qwen3_5_text requires layer_types of length num_hidden_layers"
            )
        attn_output_gate = config.get("attn_output_gate", True)
        if not isinstance(attn_output_gate, bool):
            raise ArtifactError("attn_output_gate must be a boolean")
        lin_k_heads = _positive(
            config.get("linear_num_key_heads"), "linear_num_key_heads"
        )
        lin_v_heads = _positive(
            config.get("linear_num_value_heads"), "linear_num_value_heads"
        )
        if lin_v_heads % lin_k_heads:
            raise ArtifactError(
                "linear_num_value_heads must be divisible by linear_num_key_heads"
            )
        lin_k_dim = _positive(config.get("linear_key_head_dim"), "linear_key_head_dim")
        lin_v_dim = _positive(
            config.get("linear_value_head_dim"), "linear_value_head_dim"
        )
        lin_conv_k = _positive(
            config.get("linear_conv_kernel_dim"), "linear_conv_kernel_dim"
        )
        key_dim = lin_k_heads * lin_k_dim
        val_dim = lin_v_heads * lin_v_dim
        conv_dim = 2 * key_dim + val_dim
        q_out_width = heads * head_dim * (2 if attn_output_gate else 1)

        for i in range(layers):
            ai, ao, mi, mo = (sc[key][i] for key in _DIMS)
            if ao != mi or (i + 1 < layers and mo != sc["attention_input_dims"][i + 1]):
                raise ArtifactError(
                    f"Residual dimensions are disconnected at layer {i}"
                )
            prefix = f"model.layers.{i}"
            if layer_types[i] == "linear_attention":
                shapes.update(
                    {
                        f"{prefix}.linear_attn.in_proj_qkv.weight": (conv_dim, ai),
                        f"{prefix}.linear_attn.in_proj_z.weight": (val_dim, ai),
                        f"{prefix}.linear_attn.in_proj_b.weight": (lin_v_heads, ai),
                        f"{prefix}.linear_attn.in_proj_a.weight": (lin_v_heads, ai),
                        f"{prefix}.linear_attn.conv1d.weight": (
                            conv_dim,
                            1,
                            lin_conv_k,
                        ),
                        f"{prefix}.linear_attn.A_log": (lin_v_heads,),
                        f"{prefix}.linear_attn.dt_bias": (lin_v_heads,),
                        f"{prefix}.linear_attn.norm.weight": (lin_v_dim,),
                        f"{prefix}.linear_attn.out_proj.weight": (ao, val_dim),
                    }
                )
            else:
                shapes.update(
                    {
                        f"{prefix}.self_attn.q_proj.weight": (q_out_width, ai),
                        f"{prefix}.self_attn.k_proj.weight": (kv_heads * head_dim, ai),
                        f"{prefix}.self_attn.v_proj.weight": (kv_heads * head_dim, ai),
                        f"{prefix}.self_attn.o_proj.weight": (ao, heads * head_dim),
                        f"{prefix}.self_attn.q_norm.weight": (head_dim,),
                        f"{prefix}.self_attn.k_norm.weight": (head_dim,),
                    }
                )
            shapes.update(
                {
                    f"{prefix}.mlp.gate_proj.weight": (intermediate, mi),
                    f"{prefix}.mlp.up_proj.weight": (intermediate, mi),
                    f"{prefix}.mlp.down_proj.weight": (mo, intermediate),
                    f"{prefix}.attn_shortcut_Q": (ai, ao),
                    f"{prefix}.mlp_shortcut_Q": (mi, mo),
                }
            )
        return shapes

    for i in range(layers):
        ai, ao, mi, mo = (sc[key][i] for key in _DIMS)
        if ao != mi or (i + 1 < layers and mo != sc["attention_input_dims"][i + 1]):
            raise ArtifactError(f"Residual dimensions are disconnected at layer {i}")
        if family == "llama" and ai != ao:
            raise ArtifactError(
                "Llama runtime requires equal attention input/output widths"
            )
        prefix = f"model.layers.{i}"
        for proj, width in (
            ("q", heads * head_dim),
            ("k", kv_heads * head_dim),
            ("v", kv_heads * head_dim),
        ):
            shapes[f"{prefix}.self_attn.{proj}_proj.weight"] = (width, ai)
            if family == "qwen2":
                shapes[f"{prefix}.self_attn.{proj}_proj.bias"] = (width,)
        shapes.update(
            {
                f"{prefix}.self_attn.o_proj.weight": (ao, heads * head_dim),
                f"{prefix}.mlp.gate_proj.weight": (intermediate, mi),
                f"{prefix}.mlp.up_proj.weight": (intermediate, mi),
                f"{prefix}.mlp.down_proj.weight": (mo, intermediate),
                f"{prefix}.attn_shortcut_Q": (ai, ao),
                f"{prefix}.mlp_shortcut_Q": (mi, mo),
            }
        )
    return shapes


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weight_files(path: Path) -> list[Path]:
    single = path / "model.safetensors"
    if single.exists():
        return [single]
    shards = sorted(path.glob("model-*-of-*.safetensors"))
    if shards:
        return shards
    raise ArtifactError("No model.safetensors or sharded safetensors files found")


def validate_directory(path: Path, *, verify_hash: bool = True) -> dict:
    from safetensors import safe_open

    config = json.loads((path / "config.json").read_text())
    shapes = validate_config(config)
    weight_digests = config["slicegpt_artifact"]["weights"]
    family = config.get("model_type")
    expected_dtype = {"float16": "F16", "bfloat16": "BF16", "float32": "F32"}[
        config.get("torch_dtype", config.get("dtype"))
    ]
    seen: dict[str, str] = {}
    for filename, expected_sha in sorted(weight_digests.items()):
        tensor_path = path / filename
        if not tensor_path.is_file():
            raise ArtifactError(f"Missing weight file: {filename}")
        if verify_hash and sha256(tensor_path) != expected_sha:
            raise ArtifactError(f"{filename} SHA-256 mismatch")
        with safe_open(tensor_path, framework="np") as weights:
            for name in weights.keys():
                if name in seen:
                    raise ArtifactError(f"Duplicate tensor across shards: {name}")
                if name not in shapes:
                    raise ArtifactError(f"Checkpoint has unexpected tensor: {name}")
                tensor = weights.get_slice(name)
                allowed_dtypes = {expected_dtype}
                if family == "qwen3_5_text" and name.endswith(
                    _QWEN3_5_FP32_ALLOWED_SUFFIXES
                ):
                    allowed_dtypes.add("F32")
                if (
                    tuple(tensor.get_shape()) != shapes[name]
                    or tensor.get_dtype() not in allowed_dtypes
                ):
                    raise ArtifactError(f"Tensor shape/dtype mismatch: {name}")
                seen[name] = filename
    if set(seen) != set(shapes):
        raise ArtifactError("Checkpoint has missing or unexpected tensors")
    if set(weight_digests) != {"model.safetensors"}:
        index_path = path / "model.safetensors.index.json"
        if not index_path.is_file():
            raise ArtifactError(
                "Sharded artifact requires model.safetensors.index.json"
            )
        index_data = json.loads(index_path.read_text())
        if index_data.get("weight_map") != seen:
            raise ArtifactError(
                "model.safetensors.index.json weight_map does not match shards"
            )
    return config


def seal_directory(
    path: Path,
    *,
    original_hidden_size: int,
    base_model_id: str,
    base_revision: str,
    model_license: str,
    calibration: dict,
) -> None:
    config = json.loads((path / "config.json").read_text())
    files = _weight_files(path)
    config["slicegpt_artifact"] = {
        "schema_version": SCHEMA,
        "producer": {
            "name": "vllm-hust-slicegpt",
            "version": __version__,
            "legacy_source_commit": LEGACY_SOURCE_COMMIT,
        },
        "base_model": {
            "id": base_model_id,
            "revision": base_revision,
            "license": model_license,
        },
        "original_hidden_size": original_hidden_size,
        "calibration": calibration,
        "weights": {f.name: sha256(f) for f in files},
    }
    validate_config(config)
    temporary = path / ".config.json.tmp"
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    temporary.replace(path / "config.json")
    validate_directory(path, verify_hash=False)


def checked_weights(config: dict, weights):
    """Validate streamed source tensors before vLLM packs their QKV/MLP names."""
    shapes = validate_config(config)
    seen = set()
    for name, tensor in weights:
        if name not in shapes or name in seen:
            raise ArtifactError(f"Unexpected or duplicate runtime tensor: {name}")
        if tuple(tensor.shape) != shapes[name]:
            raise ArtifactError(f"Runtime tensor shape mismatch: {name}")
        seen.add(name)
        yield name, tensor
    if seen != set(shapes):
        raise ArtifactError(f"Missing runtime tensors: {sorted(set(shapes) - seen)}")
