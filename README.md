# Sudoku FLM · 9×9 数独求解

## 1. 任务目标

以非自回归的 Gaussian Flow Language Model（FLM）为基线，提出并实现一项算法改进，检验其对三档数独整盘准确率和计算开销的影响。主实验须改变算法规则，仅调整已有超参数不满足要求。

[基线复现](experiments/repro-v1/README.md) · [噪声敏感性](experiments/noise-v1/README.md) · [Hard 开发集对照与分析](experiments/hard-dev.md)

### Windows 接手

建议在 WSL2 Ubuntu 中使用 Git 和 uv。登录有私有仓库权限的 GitHub 账号后执行以下命令。

```bash
git clone --recurse-submodules https://github.com/ptan853/sudoku-flm.git
cd sudoku-flm
uv sync --locked
uv run pytest -q
uv run sudoku-data generate --profile smoke
uv run sudoku-data check --profile smoke
```

[已有 CPU 验证记录](experiments/cpu-smoke.json)仅用于确认流程。正式训练前先用 `nvidia-smi` 核对显卡与可用显存，再配置 CUDA 版 PyTorch 和官方训练依赖。`probe` 仅用于 CPU 检查。GPU 训练使用下文的 Lightning 入口。建议先在小样本上验证 CUDA 更新、断点恢复和开发集采样，记录峰值显存与吞吐量。6 GB 显存可从单卡微批量 16、梯度累积 16 次开始测试。

### 项目框架

用 Git 子模块将 [S-FLM 固定在 30def79](https://github.com/jdeschena/s-flm/tree/30def79976ca3b1cdcb5fcbfa0165524e44001de)，路径为 `third_party/s-flm/`。保留上游源码，项目代码集中在 `src/sudoku_flm/`。基线与改进版共用数据、训练设置和评测流程。

| 环节 | 采用的实现 | 当前进度 |
|---|---|---|
| 环境 | Python 3.12、uv、`uv.lock` | GPU 另装 configs/gpu-requirements.txt |
| 数据 | 官方生成器 + 本项目的 JSONL、开发集和校验逻辑 | 已接入 |
| 基线训练 | 官方 FLM-DiT、Gaussian Flow、交叉熵、Lightning 和 Hydra | 已验证单卡 BF16 训练和断点恢复 |
| 采样与评测 | 官方 Euler 采样器、末步 argmax、整盘精确匹配 | 已验证 GPU 开发集 180 步采样及判分 |
| 算法改进 | 继承官方 FLM 或采样器，只覆盖实验需要改动的方法 | 待确定 |
| 实验记录 | Lightning 回调记录配置、步数、耗时、GPU 型号及 GPU 小时 | 已接入 TensorBoard、CSV 和费用估算 |

官方训练和评测脚本默认读取上游数据缓存。本地验证单独读取 JSONL。后续训练用 `train`，调参用 `dev`，最终评测用 `validation`。

## 2. 数据集

按[官方数据配置](https://github.com/jdeschena/s-flm/blob/30def79976ca3b1cdcb5fcbfa0165524e44001de/configs/data/sudoku.yaml)，使用[数独生成器](https://github.com/jdeschena/s-flm/blob/30def79976ca3b1cdcb5fcbfa0165524e44001de/sudoku_generator.py)为每档生成题目与标准解。生成器从完整棋盘中移除数字，保留唯一解。题目中的 `0` 表示待填格。

| 难度 | 目标提示数 | 目标待填格数 | 训练集 | 最终评测集 |
|---|---:|---:|---:|---:|
| Easy | 40 | 41 | 48,000 | 2,000 |
| Medium | 35 | 46 | 48,000 | 2,000 |
| Hard | 30 | 51 | 48,000 | 2,000 |

三档的数据种子均为 `42`。保留官方划分的 `validation` 集用于最终评测。本项目另用种子 `1_000_000` 为每档生成 1,000 道开发题，用于调参和选择检查点。每档独立检查三个集合中的重复题面和重复答案。

### 本地运行

在仓库根目录初始化子模块并安装依赖。运行时会校验官方生成器的 SHA-256。

```bash
git submodule update --init --recursive
uv sync --locked
uv run pytest -q
uv run sudoku-data generate --profile smoke
uv run sudoku-data check --profile smoke
```

`smoke` 每档生成 4 道训练题、2 道开发题和 2 道评测题，仅用于检查流程。正式数据按[数据配置](configs/data.toml)生成，可加 `--difficulty hard` 单独处理一档。

```bash
uv run sudoku-data generate --profile benchmark
uv run sudoku-data check --profile benchmark
```

数据保存在 `data/<profile>/<difficulty>/`。每个划分对应一个 JSONL 文件，包含 `input_ids` 和 `attention_mask`。前 91 个位置为题目及起始标记，后 89 个位置为答案。生成后自动检查棋盘和划分，将数量、提示数分布及文件校验值写入 `manifest.json`。已有目录不会被覆盖，可直接运行 `check` 复查。

## 3. 评测基准

以 [S-FLM 论文表 1](https://arxiv.org/pdf/2605.11125#page=8) 中各难度的 FLM 成绩为基线。按[参考评测脚本](https://github.com/jdeschena/s-flm/blob/30def79976ca3b1cdcb5fcbfa0165524e44001de/scripts/sample/sudoku/flm.sh)，每题只生成一次，采样 180 步。

主指标为**整盘精确匹配率（Exact Match）**。每档单独计算 2,000 道题中与标准解完全一致的比例。按官方脚本，81 个数字和 8 个行分隔符均须匹配。

### CPU 流程验证

准备上方的 smoke 数据后，在项目根目录运行：

```bash
uv run --locked --group probe python -m sudoku_flm.probe
```

该命令只读取 Hard 的 4 道小样本训练题和 2 道开发题。使用官方 FLM-DiT、LUT 和 Euler 采样器，以 CPU FP32 和兼容版 RoPE 验证一次 AdamW 更新及 180 次模型调用（最后一次取 argmax）。加噪与损失在本地脚本中计算，未启用 Lightning、学习率预热或 EMA。输出位于 `outputs/probe.json`，不计入论文对比表。

## 4. 训练设置

| 项目 | 每档设置 |
|---|---|
| 初始化 | 各档从随机初始化独立训练，使用同一项算法改动 |
| 模型规模 | 参考 8 层、隐藏维度 512。若改动结构，保持参数量相近 |
| 参数更新 | 20,000 次 |
| 有效批量 | 每次更新 256 道题，可使用梯度累积 |

### 对照规则

[实验协议](configs/benchmark.toml)的 `protocol` 记录主实验要求，`baseline` 记录选用的上游默认值。GPU 入口读取其中的步数、批量、采样步数和基线配置。

- 每档独立随机初始化，三档使用相同算法改动。保持数据划分、更新次数、有效批量、采样预算和判分方式一致。显存不足时可用梯度累积。
- 基线采用 8 层、512 隐藏维、8 个注意力头，词表 12，序列长度 180。模型种子 1 与数据种子 42 分开记录。默认 AdamW、学习率 0.0003、预热 2,500 步、EMA 0.9999。若研究改动涉及其中某项，单独说明，结构改动须保持参数量相近。
- 仅用开发集选择方案和检查点。锁定方案后每档在 2,000 道最终评测题上逐题生成一次，记录实际参数量、更新次数、GPU 型号、GPU 小时及运行命令。论文成绩与本地实测分列。
- [上游未发布数独权重](https://github.com/jdeschena/s-flm/blob/30def79976ca3b1cdcb5fcbfa0165524e44001de/README.md#L17)。原始 FLM 对照使用论文表 1，如需独立复测，须先获得对应难度的训练权重。

### GPU 训练与可视化

在 Linux x86_64、Python 3.12、支持 BF16 的单卡上运行。首次安装使用以下命令。已有环境只需激活，直接运行 Python，避免 `uv sync` 清理额外安装的 CUDA 训练依赖。

```bash
uv sync --locked --group probe
uv pip install -r configs/gpu-requirements.txt
source .venv/bin/activate
uv pip check
```

在仓库根目录执行。先按第 2 节准备对应数据。以下命令重复使用 Easy 的 4 道训练题，仅检查速度和可视化。将单价改为平台实际报价。

```bash
python -m sudoku_flm.train --profile smoke --run preflight --difficulty easy \
  --steps 200 --dev-every 100 --save-every 100 --hourly-cny 2.68
tensorboard --logdir outputs --host 127.0.0.1 --port 6006
```

在 VS Code 远程窗口的 Ports 面板转发 6006，或在 Mac 上执行 `ssh -N -L 127.0.0.1:16006:127.0.0.1:6006 sudoku-gpu` 后访问 http://127.0.0.1:16006 。TensorBoard 只读事件文件，无需登录 W&B。

正式基线示例（须先生成对应难度的 benchmark 数据）：

```bash
python -m sudoku_flm.train --profile benchmark --difficulty easy --run baseline --hourly-cny 2.68
```

- 每档独立启动。默认 20,000 次更新，有效批量 256。单卡显存不足时可用 `--micro-batch 64` 累积 4 次。训练数据按种子洗牌，跨轮保留尾批。直接复用官方 FLM 损失、LUT、AdamW、学习率调度、EMA 和 Euler 采样。上游通用文本困惑度指标不参与训练。
- 每 10 步记录更新后的进度及该次更新的损失、学习率、裁剪前梯度范数。吞吐量不含开发集评测及保存。默认每 1,000 步和结束时用 EMA 在固定的前 64 道 dev 题上检查，最多取实际题数。每题 180 次模型调用，完整匹配含分隔符。开发集抽样不读取 validation，不能填入论文对比表。
- 输出在 `outputs/<profile>/<run>/<difficulty>/`。查看 `metrics.csv`、`tensorboard/`、`samples/`、`cost.json`、`config.yaml` 和 `run.json`。棋盘以蓝色表示正确保留的提示，绿色表示正确填空，红色表示错误，问号表示非数字。中间图展示连续状态逐位置取最大值的结果。平均错误数只统计待填格。
- 默认每 5,000 步和结束时保存 `checkpoints/last.ckpt`，周期检查点另按步数保留。重启时在原命令后加 `--resume`，`--steps` 是目标总步数，必须大于已保存步数。只加载自己生成的可信检查点。新实验换 `--run`，避免覆盖。
- GPU 小时按单卡训练程序运行时间估算，含开发集评估和保存，不含租机空闲、准备环境和进程间隔。报销以平台账单为准。

## 5. 改进方法

当前候选方法为三维交替 RoPE 与仅对空格加噪。题面和答案中同一格共享行列坐标，第三轴体现题面或答案身份。答案区的已知数字和分隔符全程固定，只在原空格上加噪、训练和更新。假设空间对齐与已知条件能减少空格之间的冲突。整盘评测仍覆盖完整 89 个位置。

Hard 开发集三种推理种子平均准确率为一维基线 50.87%、二维共享 51.57%、三维交替 55.63%、三维加空格掩码 58.53%。这些结果只用于比较方案。详见[实现和消融](experiments/rope-v1/README.md)、[失败案例与采样轨迹](experiments/error-v1/README.md)及[辅助损失尝试](experiments/count-v1/README.md)。

## 6. 实验安排

- **主实验**：分别训练和评测 Easy、Medium、Hard 三个模型，与论文中的 FLM 成绩逐档比较。
- **可选对照**：在相同训练量和硬件下短跑原始 FLM 与改进版，在开发集上比较准确率、训练耗时和同一批题的推理耗时。
- **资源记录**：任务周期为 5–7 天，初始算力预算为 100 元。记录关键配置、训练曲线和实际开销。若未完成主实验，报告已完成的步数、阶段结果及主要限制。

## 7. 实验结果

下表中的 FLM 成绩来自论文，实测项待填。差值为改进模型的整盘准确率减去对应的论文基线，以百分点计。

| 难度 | FLM 基线 | 改进后实测 | 差值（百分点） | 参数量 | 实际更新步数 | GPU 型号 | GPU 小时 |
|---|---:|---:|---:|---:|---:|---|---:|
| Easy | 94.2% | — | — | — | — | — | — |
| Medium | 82.7% | — | — | — | — | — | — |
| Hard | 44.5% | — | — | — | — | — | — |

提交时附数据生成、训练和评测代码及运行命令。简要分析改动效果是否随难度变化、哪项结果最能支持或挑战假设，以及下一次实验最想验证什么。

## 8. 参考资料

[任务二原文](https://app.notion.com/p/Take-Home-Exam-V3-3f5ee634c3be8094a9b8e3e8a52a867a) · [S-FLM 官方仓库](https://github.com/jdeschena/s-flm) · [FLM 训练脚本](https://github.com/jdeschena/s-flm/blob/30def79976ca3b1cdcb5fcbfa0165524e44001de/scripts/train/sudoku/flm.sh)
