# vLLM-HUST SliceGPT

SliceGPT 离线工具链与按需启用的 vLLM 模型插件，包含 Llama、Qwen2/Qwen2.5
以及 Qwen3.5/3.6/3.8 稠密混合架构（Gated DeltaNet + Full Attention）实现。作者、上游代码及 legacy PR/commit 见 [PROVENANCE.md](PROVENANCE.md)。

**状态：已完成独立候选宿主上的 CUDA（A800）与昇腾 910B2 `enforce_eager=True` 实机验收（Gate 1/2/3/5/6），尚未集成进 `vllm-hust-engine` R11 集合版。**
两个 wheel 可独立安装；Runtime 带 ECPA 0.3 静态 Bundle，安装后默认不注册模型。
Gate 4 宿主观测点（`runtime_effective`）与图模式（`enforce_eager=False`）仍待推进；定量性能与精度证据按组织托管规则统一存放在 benchmark 仓库，详见 [验证记录](docs/validation.md)、[910B2/A800 Qwen2/Llama 实测报告](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/reports/slicegpt-ascend-910b2-20261206/README.md) 与 [A800 Qwen3.8-27B 实测报告](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/fca6e4f14a50ac90e5b65bd76ce588ea2da4a5db/reports/slicegpt-qwen38-27b-a800-20261226/README.md)。

## 包与兼容边界

| 包 | 内容 | 环境 |
| --- | --- | --- |
| `vllm-hust-slicegpt-toolkit` | 校准、旋转、裁剪、转换 CLI | Transformers 4.41.0；Torch 2.6–2.11 |
| `vllm-hust-slicegpt` | 产物校验、模型实现、插件入口、ECPA Manifest | 宿主单独安装；不引入校准依赖 |

Toolkit 依赖轻量 Runtime wheel 以共用产物格式，但不安装 vLLM。
Toolkit 和 serving 使用独立环境，避免 Transformers 版本冲突。
静态发现和包导入均不加载模型或初始化设备。

代码审查与独立验收宿主固定为 vLLM-HUST `3e67bc6b5734f98600bb171039b375f2c4f2d2ea`
（对应 `0.29.1.post1.dev298+g3e67bc6b5` 干净构建）及 vLLM-Ascend
`83a519c8e915938724369c6d6232d73a425a1034`。
Manifest 固定 public version；入口另检查 commit 后缀，拒绝未知、dirty、
官方同名版本以及旧宿主内置 SliceGPT 的重复注册。版本匹配不是硬件实测承诺。
当前运行模式限制为 **TP=1、PP=1、eager、未量化权重**，适用模型为稠密架构的
Llama、Qwen2/Qwen2.5 与 Qwen3.5/3.6/3.8（`SliceGPTQwen3_5ForCausalLM`；其中
Qwen3.5/3.6/3.8 的离线校准转换命令 `slicegpt-qwen35` 需在 `transformers>=4.57` / `5.x`
环境中执行，已完成 CUDA A800 实机验收；昇腾 910B2 上因固定宿主组合
`vllm g3e67bc6b5` 与 `vllm-ascend g83a519c8e` 存在上游 Mamba/GDN 接口漂移，原生稠密
Qwen3.8-27B 亦无法在该宿主组合完成前向推理，需待同步后的 `vllm-ascend` 候选底座再做 NPU 验收）。

与 `vllm-hust-engine` R11 集合版（`2026.11.26.11`，主打 Qwen3.5-35B-A3B BF16 TP2 FULL 图，
底座固定为 `vllm 0.28.1.post1.dev143+gf18cf803c` 与 `vllm-ascend g74f0c0a27`）的关系：
本插件当前作为独立单卡稠密模型剪枝 MOD 维护，未并入 R11 默认集成栈；直接安装进
R11 环境会被 `compatibility.py` 主动拒绝，避免未验证的跨底座静默运行。

## 构建和安装

在仓库根目录执行：

```bash
uv venv .venv-build --python 3.11
uv pip install --python .venv-build/bin/python build
.venv-build/bin/python -m build packages/runtime --outdir dist
.venv-build/bin/python -m build packages/toolkit --outdir dist

uv venv .venv-toolkit --python 3.11
uv pip install --python .venv-toolkit/bin/python dist/vllm_hust_slicegpt-0.1.0a1-py3-none-any.whl dist/vllm_hust_slicegpt_toolkit-0.1.0a1-py3-none-any.whl
```

Serving 环境先按照宿主构建说明安装上述固定 commit。需要匹配的 Torch、CUDA
或 CANN 编译产物；不要复制旧环境的 `.so` 到新源码。完成宿主安装后执行：

```bash
uv pip install --python .venv-serving/bin/python dist/vllm_hust_slicegpt-0.1.0a1-py3-none-any.whl
uv pip install --python .venv-serving/bin/python 'vllm-hust-ext @ git+https://github.com/vLLM-HUST/extension-manager.git@98903e416bdb593186b8245fd95180dafde995b9'
```

这里 `.venv-serving` 表示已完成宿主安装的环境。
无 vLLM 的环境也能安装和检查 Bundle；兼容状态应为 unverified/degraded，不能启动推理。

## 从原始模型构造产物

先将原始模型及 tokenizer 的固定 revision 下载到本地。以下变量由实验者填写，
revision 不要使用浮动 `main`：

```bash
export BASE_MODEL_DIR=/path/to/pinned/Qwen2.5-model
export BASE_MODEL_ID=Qwen/Qwen2.5-0.5B
export BASE_REVISION=REPLACE_WITH_IMMUTABLE_MODEL_REVISION
export MODEL_LICENSE=REPLACE_WITH_MODEL_LICENSE_ID_OR_URL
export DATASET_REVISION=REPLACE_WITH_IMMUTABLE_WIKITEXT_REVISION
export DATASET_LICENSE=REPLACE_WITH_DATASET_LICENSE_ID_OR_URL

.venv-toolkit/bin/slicegpt-compress \
  --model "$BASE_MODEL_ID" --model-path "$BASE_MODEL_DIR" \
  --dtype fp32 --device cuda:0 --sparsity 0.25 --round-interval 8 \
  --cal-dataset wikitext2 --cal-dataset-revision "$DATASET_REVISION" \
  --cal-dataset-license "$DATASET_LICENSE" \
  --cal-nsamples 128 --cal-batch-size 1 --cal-max-seqlen 2048 \
  --seed 42 --final-orientation pca --save-dir artifacts/sliced \
  --skip-final-eval --no-wandb

.venv-toolkit/bin/slicegpt-convert-qwen2 \
  --sliced-dir artifacts/sliced --pt-name Qwen2.5-0.5B_0.25.pt \
  --base-model-path "$BASE_MODEL_DIR" --out-dir artifacts/qwen2-v1 \
  --base-model-id "$BASE_MODEL_ID" --base-revision "$BASE_REVISION" \
  --model-license "$MODEL_LICENSE" \
  --calibration-record artifacts/sliced/calibration.json

.venv-toolkit/bin/slicegpt-artifact validate artifacts/qwen2-v1
```

Llama 使用相同构造流程和 `slicegpt-convert-llama`。中间文件名为
`<model 名称>_<sparsity>.pt`；转换使用 `weights_only=True`，默认 `--dtype auto`
保留切片权重精度（`float16`/`bfloat16`/`float32`，必要时可用 `--dtype` 显式指定）。
正式产物为 safetensors，不执行模型目录的 Python 代码。输出目录必须不存在，
通过验证后才原子发布。校准记录保存 dataset revision/license/fingerprint 和采样参数。
未提供 `--calibration-record` 时明确记录 `not-recorded`，不补造实验记录。

## 迁移已有 v12cuda / legacy checkpoint

历史 `model_type=slicegpt_qwen2` 和 `model_type=qwen2` 的 SliceGPT 产物通过显式迁移统一：

```bash
.venv-toolkit/bin/slicegpt-artifact migrate /path/to/v12cuda artifacts/v12-v1 \
  --original-hidden-size 5120 \
  --base-model-id Qwen/Qwen2.5-14B-Instruct \
  --base-revision "$BASE_REVISION" --model-license "$MODEL_LICENSE" \
  --calibration-record /path/to/verified-calibration.json
```

迁移保留原目录，复制权重到新目录，需预留磁盘空间；不会重新执行 PCA。
仅接受已知 SliceGPT 架构，不能将 dense 模型改名冒充。见 [产物格式](docs/artifact.md)。

## 启用、运行、停用

在 serving 环境内执行；`MODEL_DIR` 是已验证的本地 v1 产物：

```bash
vllm-hust-ext extension list
vllm-hust-ext extension inspect org.vllm-hust.slicegpt
vllm-hust-ext extension check org.vllm-hust.slicegpt
vllm-hust-ext extension plan org.vllm-hust.slicegpt
vllm-hust-ext extension render org.vllm-hust.slicegpt
slicegpt-artifact validate "$MODEL_DIR"
vllm-hust-ext extension enable org.vllm-hust.slicegpt
vllm-hust-ext run -- vllm serve "$MODEL_DIR" --enforce-eager --tensor-parallel-size 1 --pipeline-parallel-size 1
```

`enable` 保存下次启动意图，不等于当前兼容或模型已经执行。
入口仅在 Manager 的 `VLLMHUST_EXT_ENABLED_BUNDLES` 包含本 Bundle 时注册。
Manager 合并白名单并保留 Ascend；本包不覆盖 `VLLM_PLUGINS`。无需 `--trust-remote-code`。

```bash
vllm-hust-ext extension disable org.vllm-hust.slicegpt
# 停止旧 serving 进程，再启动普通 dense 模型验证原生路径。
vllm-hust-ext extension forget org.vllm-hust.slicegpt
uv pip uninstall --python .venv-serving/bin/python vllm-hust-slicegpt
```

停用和回滚需要重启，不能热卸载已导入的模型。禁用后压缩模型应拒绝加载；
原生路径恢复指普通 dense 模型恢复原有行为。Toolkit 环境卸载两个 SliceGPT 包。
卸载不删除用户模型目录。回滚步骤见 [验收与恢复](docs/acceptance.md)。

## Ascend 与运行证据

Ascend 候选 `83a519c8e915938724369c6d6232d73a425a1034` 已更换旧 RoPE 路径。
本包只在 SliceGPT 自有模块上做选择，不修改宿主 platform、全局 RoPE 类或架构判断：
Qwen2 与 Llama 在 NPU 上默认对 TP=1 未量化 ND 权重启用预转置直调 `torch.mm`/`torch.addmm`
（`SLICEGPT_NPU_FAST_LINEAR=0` 可退回宿主 `Linear` 封装）、拆分 Q/K/V 预转置配合共享 cos/sin 表
`npu_apply_rotary_pos_emb`（`SLICEGPT_NPU_SPLIT_QKV=0` 可退回合并 QKV + `npu_rotary_mul`；
`SLICEGPT_NPU_HOST_ROPE=1` 可退回宿主 `AscendRotaryEmbedding` `forward_oot`，
`SLICEGPT_NPU_NATIVE_ROPE=1` 可退回 `forward_native`），并在模型自有 eager `Attention` 实例上
设置 `use_direct_call=True`（`SLICEGPT_NPU_DIRECT_ATTN=0` 可退回 custom-op 路径）。
NPU 入口要求 Ascend distribution version 包含该候选 commit 的干净 `g<sha>` 后缀；
不可追溯的版本拒绝运行。已在昇腾 910B2 完整自定义算子栈与 NVIDIA A800 上完成
`enforce_eager=True` 实机验收（Gate 1/2/3/5/6），完整定量证据见
[验证记录](docs/validation.md) 与
[benchmark 实测报告](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/2fb7d8905584b06df1098042144107282c8916a8/reports/slicegpt-ascend-910b2-20261206/README.md)。

插件不自行发送 `runtime_effective`。当前 general-plugin loader 的
`discovered/resolved/invoked` 只证明加载生命周期。完整验收需要宿主在实际执行
进程中观察 SliceGPT 处理请求，并绑定 plan/launch/process 身份；此观测点尚未交付。

## 测试

```bash
uv pip install --python .venv-toolkit/bin/python pytest
CUDA_VISIBLE_DEVICES='' .venv-toolkit/bin/python -m pytest -q
```

测试包含真实 tiny Llama/Qwen2 的 CPU 校准与旋转，检查零裁剪 logits 一致性、
切片后前向计算，以及真实 safetensors 转换。合成模型结果仅验证功能，不能作为
真实模型精度、吞吐或显存结论。CI 另验干净 wheel 生命周期。
