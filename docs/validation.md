# Validation record — 2026-10-03

This record separates CPU functionality and packaging from pending hardware
qualification. No new model quality, throughput or memory claim is made.

## Executed checks

Environment: Linux x86_64, Python 3.11.15, Torch 2.11.0,
Transformers 4.41.0, NumPy 1.26.4, safetensors 0.8.0, pytest 9.0.3.
Tests run with `CUDA_VISIBLE_DEVICES=''` and do not reserve a GPU.

| Check | Result |
| --- | --- |
| `CUDA_VISIBLE_DEVICES='' .venv-toolkit/bin/python -m pytest -q` | 44 passed |
| Tiny Llama/Qwen2 CPU calibration, full-width rotation and actual slicing | Passed; full-width logits checked against the original random models |
| Real rotated tiny state to canonical safetensors via both public converter CLIs | Passed |
| Corrupt hash, malformed residual graph, missing/duplicate tensors, unknown schema | Rejected as expected |
| Disabled entrypoint in a fresh subprocess without vLLM/torch imports | Passed |
| Active registration/idempotence, foreign ownership, unknown/shadowed host versions | Passed with an explicitly synthetic registry, not a serving host |
| Model-local native RoPE dispatch | Unit test passed; not an NPU numerical result |
| Four command-line `--help` entrypoints | Passed |
| Runtime and Toolkit sdist + wheel builds | Passed using hatchling 1.32.4 |
| Wheel archive inspection | Includes entrypoints, static manifest and license files; no weights, caches or environments |
| Ruff lint and format checks | Passed for new runtime, CLI, tests and scripts |

The original legacy source is retained under its notices. Numerical tests found
two reproducible inherited failures: RMSNorm model embeddings were centered even
though those models do not subtract the mean, and the Qwen2 compressed decoder
returned a Tensor instead of the tuple consumed by Transformers 4.41. Both were
fixed; the zero-slice tests now pass for Llama and Qwen2. This is a correctness
result on synthetic models, not evidence of improved 14B perplexity.

## Clean wheel environment

The Runtime wheel was installed in a fresh environment containing only it,
safetensors, packaging, platformdirs and Manager `0.2.0.dev0`, built from
`52e96021c8017938b133ddba895795a13f707568`. Neither torch nor vLLM was installed.

The same clean-wheel lifecycle is now a Python 3.10/3.12 CI matrix pinned to
Manager `98903e416bdb593186b8245fd95180dafde995b9`; this newer packaging check
does not change the pending serving and observer gates below.

`scripts/check_wheel.py` passed static discovery, inspect/validate/check/plan/render,
disabled import, enable-intent/environment composition, unknown-host launch
refusal, disable, explicit saved-configuration rollback and forget. Uninstall
then removed both the importable runtime package and the Bundle registration.
Compatibility correctly remained unverified in the absence of a host.

The check uses an isolated temporary Manager config. It does not alter a user's
existing enabled extensions. The wheel was tested away from its source directory.

## Hardware qualification update — 2026-12-07

Following PR #6/#7 (CUDA and Ascend NPU Stage-1/Stage-2 fast paths for Qwen2 and
Llama), PR #9 (BF16/FP32 dtype preservation in converters and toolkit RMSN BF16
variance upcast), and PR #10 (`scripts/check_serving_gates.py`), real-device
serving qualification in `enforce_eager=True` mode has been executed on the pinned
Ascend 910B2 full custom-kernel host (`vllm 0.29.1.post1.dev298+g3e67bc6b5` +
`vllm-ascend 0.25.1rc2.dev754+hust.20260903.4.g83a519c8e`, CANN 9.1.0) and NVIDIA
A800 CUDA:

- **Trusted evidence archive** (per PR #3 benchmark-only custody policy, all
  quantitative latency, throughput, and perplexity measurements are hosted exclusively
  in the organization benchmark repository, not in this source repository):
  `vLLM-HUST/llm-workloads-and-benchmarks` commit
  `2fb7d8905584b06df1098042144107282c8916a8`,
  `reports/slicegpt-ascend-910b2-20261206/README.md` (with `SHA256SUMS` and
  `verify.py`).
- **Completed serving gates (Ascend 910B2, `enforce_eager=True`)**:
  - Gate 1 (installed + disabled dense baseline with no SliceGPT registration/import
    and preserved `ascend` plugin): passed.
  - Gate 2 (enabled SliceGPT artifact validation, model loading, and real generation
    for both `SliceGPTQwen2ForCausalLM` and `SliceGPTLlamaForCausalLM`): passed.
  - Gate 3 (real-device quality/perplexity parity and cross-platform CUDA/NPU token
    parity, including BF16 conversion): archived in the benchmark repository above.
  - Gate 5 (native dense recovery after `disable`, saved-configuration rollback,
    `disable` + `forget`, and wheel uninstall/reinstall): passed.
  - Gate 6 (rejection of future artifact schema, unsupported/dirty host builds,
    TP>1, PP>1, non-eager, quantization, corrupt SHA-256 checkpoint, duplicate
    architecture ownership, and live `enforce_eager=False` launch): passed.
- **CPU test suite**: `CUDA_VISIBLE_DEVICES='' .venv-toolkit/bin/python -m pytest -q`
  now covers 71 passing tests (5 skipped without CUDA/NPU hardware).

## Qwen3.5/3.6/3.8 dense hybrid update — 2026-12-26

Added `SliceGPTQwen3_5ForCausalLM` (`model_type=qwen3_5_text`, sharded
`slicegpt-artifact/1` support, zero-centered `GemmaRMSNorm (1 + weight)` fusion,
and streaming `slicegpt-qwen35` CLI for `transformers >= 4.57 / 5.x`):

- **CPU & zero-slice rotational invariance**: verified on synthetic hybrid
  `Qwen3_5` (Gated DeltaNet + Full Gated Attention) and real `Qwen3.5-0.8B`
  (24 layers) with full-width logits parity; sharded safetensors seal/verify
  and clean-wheel lifecycle (`scripts/check_wheel.py`) pass.
- **NVIDIA A800 CUDA (`vllm 0.29.1.post1.dev298+g3e67bc6b5`, `enforce_eager=True`)**:
  completed `Qwen3.8-27B` BF16 offline calibration, sharded artifact sealing,
  serving perplexity parity vs toolkit reference, multi-domain chat-template
  calibration A/B verification, and full `scripts/check_serving_gates.py`
  acceptance (Gates 1, 2, 5a/5b/5c, and all Gate 6 rejections) on the pinned host.
  - **Trusted evidence archive** (per PR #3 benchmark-only custody policy):
    `vLLM-HUST/llm-workloads-and-benchmarks` commit
    `fca6e4f14a50ac90e5b65bd76ce588ea2da4a5db` (PR #890),
    `reports/slicegpt-qwen38-27b-a800-20261226/README.md` (with `SHA256SUMS`,
    `manifest.json`, and `verify.py`).
- **Ascend 910B2 NPU host boundary (`vllm g3e67bc6b5` + `vllm-ascend g83a519c8e`)**:
  probed unmodified dense `Qwen3.8-27B` on single 910B2 and identified two
  upstream host-pair incompatibilities blocking all GDN/Mamba models on this
  pinned Ascend build: (1) `AscendMambaManager.get_num_blocks_to_allocate()` in
  `vllm_ascend/patch/platform/patch_mamba_manager.py` lacks the `prefill_end`
  keyword argument passed by `vllm g3e67bc6b5` (`kv_cache_coordinator.py:226`);
  (2) `vllm_ascend/ops/gdn.py:525` passes `None` (`mixed_qkv_non_spec`) into
  `vllm`'s `rearrange_mixed_qkv()`, raising `TypeError` in `torch.split`.
  NPU qualification for `SliceGPTQwen3_5ForCausalLM` therefore remains pending a
  synced `vllm-ascend` host build; `Qwen2.5-14B` and `Llama-2-7B` remain
  hardware-verified on 910B2.

## Remaining pending gates

- **Gate 4 (`runtime_effective`)**: A host-owned SliceGPT owning-process execution
  observer is not yet delivered by the host. `runtime_effective` remains explicitly
  `null` in all serving receipts and is never forged.
- **Graph-mode serving (`enforce_eager=False`)**: SliceGPT currently enforces
  `enforce_eager=True` in `compatibility.py`; ACLGraph/CUDAGraph support remains
  future work before admission to graph-mode public leaderboards.

## Historical baseline note (2026-10-03)

- Current CUDA host candidate: `3e67bc6b5734f98600bb171039b375f2c4f2d2ea`.
- Current Ascend source candidate: `83a519c8e915938724369c6d6232d73a425a1034`.
- The inspected local vLLM checkout had compiled-version metadata
  `0.20.1.post1.dev315+g39fef6206.dirty` despite a newer source branch, and had no
  installed vLLM distribution metadata in its development environment. It cannot
  qualify the pinned 0.29.1 source candidate. No old `.so` files were copied into a
  new host and no existing research environment or workload was changed.
