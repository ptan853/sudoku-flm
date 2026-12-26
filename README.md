# Sudoku FLM

**让数独的每一格按自己的节奏求解。** 在同一盘里，高置信度的格子先确定，其他格子继续利用更新后的上下文推理。模型并行预测全部 81 个数字，采用三维交错 RoPE、逐格独立时间训练和最大概率调度。

[研究报告 PDF](docs/sudoku-flm.pdf) · [交互报告下载](https://github.com/ptan853/sudoku-flm/releases/latest/download/report.html) · [方法与公式](docs/method.md) · [复现指南](docs/reproduce.md) · [完整提交包](https://github.com/ptan853/sudoku-flm/releases/latest/download/sudoku-flm-task2.zip)

## 当前正式结果

| 难度 | [论文 FLM](https://arxiv.org/abs/2605.11125) | 自跑 FLM | 逐格动态 FLM | 相对自跑提升 |
|---|---:|---:|---:|---:|
| Easy | 94.20% | 95.55% | **95.85%** | +0.30 个百分点 |
| Medium | 82.70% | 80.80% | **94.20%** | +13.40 个百分点 |
| Hard | 44.50% | 49.45% | **81.10%** | +31.65 个百分点 |

每档从头训练 20,000 步，有效批量 256。正式评测每档 2,000 题，每题生成一次，180 次前向，整盘完全匹配才计对。

Hard 多解对 **633 题**。Easy 仅多解对 6 题，固定线索版在该档表现最好（98.40%）。表中独立均匀版是看到预登记分层版 Hard 成绩后追加的对照。[全部对照与开销](SUBMISSION.md) · [逐题分析](docs/order.md)

## 生成顺序

![三档开发题在不同前向步数的累计定格比例及平均定格步](docs/completion.svg)

开发集每档 1,000 题。第 10 步时，Hard 有 82.9% 的棋盘已全部定格，包含答错的题。实验仍跑满 180 步，实际 GPU 加速尚未验证。[步数分布](docs/probability.svg) · [逐步统计](experiments/rho-dev/completion.csv)

## 快速开始

**复核报告数字**　下载并解压[完整提交包](https://github.com/ptan853/sudoku-flm/releases/latest/download/sudoku-flm-task2.zip)，在解压目录运行 `python verify.py`。只需 Python 3.12 标准库，可重算 15 组正式成绩。

**运行项目**　使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，从包含固定版本 [S-FLM](https://github.com/jdeschena/s-flm/tree/30def79976ca3b1cdcb5fcbfa0165524e44001de) 的仓库开始。

```bash
git clone --recurse-submodules https://github.com/ptan853/sudoku-flm.git
cd sudoku-flm
uv sync --locked --group probe
uv run --locked --group probe pytest -q
uv run --locked --group probe sudoku-data generate --profile smoke
uv run --locked --group probe sudoku-data check --profile smoke
```

[数据与训练配置](configs/benchmark.toml) · [模型入口](experiments/time-max/entry.py) · [时间调度](src/sudoku_flm/token_time.py) · [正式评测](src/sudoku_flm/final_eval.py) · [GPU 训练与完整核验](docs/reproduce.md)
