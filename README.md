# MiniMax H3 FL2VA 决赛候选

项目通过 InfiniLM 与 InfiniCore 的官方 `fl2va` 入口运行。同步在 InfiniLM 引擎内完成。九齿生成的 H3 注意力接受不同序列长度、每卡头数和符合 AOT 接口的步长。默认启用 `64×64` 的 `bf16_q` H3 注意力、跨层融合 AdaLN、四路主干投影权重预转置（`SS5_H3_PRETRANSPOSE`）与泛化两块双流归约重叠（`SS5_H3_OVERLAP`，TP8 且序列长度不少于 2,048 时自动生效，其他配置保持整块执行），Qwen3-VL 默认采用原生因果注意力。设 `SS5_NT_CAUSAL_ATTN=1` 可启用九齿因果注意力。设 `SS5_NT_ATTN=0 SS5_NT_ADALN=0` 可关闭全部可切换优化并运行原生对照。

[源版本锁](source-lock.json)固定 InfiniCore（`finals`）、InfiniLM（`finals-v2`）和九齿（`finals`）的提交。设备代码使用九齿 0.26.0+ss5.2 生成。初赛复现使用 [v3-ss5-minimal](https://github.com/Yuuki-git/minimax-h3-8gpu/tree/v3-ss5-minimal)。

## 离线输入

使用主办方的 gfx936 镜像、Python 3.11、DTK 26.04、海光 Torch 2.9.0+das.opt1.dtk2604、Triton 3.5.1+das.opt1.dtk2604.torch290 与 FlashAttention 2.6.1+das.opt1.dtk2604.torch290。代码生成使用一张可见的 gfx936 卡。视频生成的 `--gpus` 按实际分配和模型的张量并行约束指定。构建并发为 8。可用 `SS5_VENDOR_PYTHON` 指定主办方现有基础 Python，构建及运行各使用独立 venv。

离线输入目录包括以下内容。

| 路径 | 内容 |
| --- | --- |
| `src/InfiniCore`、`src/InfiniLM`、`src/ninetoothed-ss5` | 能读取源版本锁提交的本地 Git 仓库。Core 需在相应子目录提供 `third_party/spdlog`、`submodules/InfiniRT`、`submodules/InfiniOps`、`submodules/InfiniCCL`。LM 需 `third_party/spdlog`、`third_party/json`。子模块按父仓库的提交固定。 |
| `src/xmake`、`src/xmake-repo` | 源版本锁固定的 Git 仓库。xmake 含其固定的递归子模块。 |
| `src/torchvision` | 镜像未提供 torchvision 0.24.0 时使用的官方 `v0.24.0` Git 源码。 |
| `wheels/`、`wheel-sha256.json` | Python 3.11 Linux x86-64 的 `requirements.txt` 依赖及传递依赖，外加源版本锁固定的 NumPy 1.26.4 代码生成 wheel。JSON 将每个 wheel 文件名映射到 SHA256。 |
| `xmake-pkgs/boost-1.92.0.tar.gz`、`xmake-pkgs/pybind11-v3.1.0.zip` | Boost 1.92.0 CMake 源包和 pybind11 3.1.0 ZIP，准备脚本核对固定 SHA256。 |

源码包解压后含 `finals-entry/` 和 `offline-inputs/src/` 中的三个候选 Git 仓库。依赖通过上表的路径提供。准备脚本从固定提交导出源码，以本地 wheelhouse 安装 Python 依赖，并保留来源、版本和哈希记录。

## 网页终端运行

在网页终端当前目录解包，从 `finals-entry/` 中运行。将 `FINALS_INPUTS`、`FINALS_MODEL`、`FINALS_GPUS` 和 `FINALS_REFERENCE` 指向实际离线输入、主办方权重、已分配设备序号和初赛 S6 同参 PyTorch 参考视频。

```bash
export IFAB_WORKSPACE_ROOT="${IFAB_WORKSPACE_ROOT:-$(cd .. && pwd -P)}"
export SS5_OPT_WORK="$IFAB_WORKSPACE_ROOT/h3-finals"
bash scripts/prepare.sh --offline "$FINALS_INPUTS"
bash scripts/build.sh
bash scripts/run.sh batch --cases scripts/finals-cases.json \
  --output-dir "$SS5_OPT_WORK/results/finals" -- \
  --model-path="$FINALS_MODEL" --gpus="$FINALS_GPUS"
bash scripts/run.sh compare --reference-video "$FINALS_REFERENCE" \
  --native-video "$SS5_OPT_WORK/results/finals/standard/infinilm_fl2va.mp4" \
  --output-dir "$SS5_OPT_WORK/results/compare" -- --model-path="$FINALS_MODEL"
```

先运行 320×384 的 2 步冒烟，再运行初赛同参用例。两例检查输出规格与九齿注意力命中。每例的 `run.log` 保留官方 profiler，`result.json` 保存实参、退出状态、媒体规格、PyAV 版本和优化计数。批量结果记录在 `batch.json`，单例失败后继续记录其余用例。指定 `--vram-devices` 和已分配的物理设备编号可附加显存采样。

`run.sh` 默认使用 Diffusers 的 `_native_flash` 后端，可通过 `DIFFUSERS_ATTN_BACKEND` 覆盖。`run.sh native` 和 `run.sh reference` 接受 `--` 后的全部官方 FL2VA 参数，包括 `--last-frame`、`--height`、`--width` 和 `--output`。也可以直接运行 `examples/minimax_h3.py fl2va`。构建后的 venv、源码及动态库位于 `SS5_OPT_WORK`，载入相应的 `PYTHONPATH` 和 `LD_LIBRARY_PATH` 即可从该 venv 调用官方入口。使用 `SS5_NT_REPORT=1` 输出分发和回退计数。
