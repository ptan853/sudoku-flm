<h1 align="center">Sudoku FLM</h1>
<p align="center"><strong>并行预测整盘数独，让每一格按自己的节奏定格。</strong></p>

<p align="center">
  <a href="docs/sudoku-flm.pdf">研究报告</a> ·
  <a href="docs/method.md">方法与公式</a> ·
  <a href="docs/reproduce.md">复现指南</a> ·
  <a href="https://github.com/ptan853/sudoku-flm/releases/latest/download/sudoku-flm-task2.zip">完整提交包</a>
</p>

![Hard 开发集第 39 题的定格回放。第 1 步确定 9 个空格，第 10 步累计 34 个，第 12 步全部 51 个空格定格。](docs/sudoku.gif)

**Hard 开发集 · 第 39 题**　深色数字是题面，蓝色是此前已定格的答案，绿色是这一步新定格的答案。右侧柱形图只统计原空格。这盘在第 12 步全部定格并答对，正式评测仍执行 180 次前向。[逐格记录](experiments/time-strat/order-example.json) · [下载交互报告](https://github.com/ptan853/sudoku-flm/releases/latest/download/report.html)

## 为什么每格需要自己的时间？

有的空格只剩一个候选数字，有的要等其他格子确定后才好判断。我们希望模型能先确定有把握的数字，让剩下的格子在下一轮看到更完整的棋盘。

| 设计 | 如何实现 |
|---|---|
| **位置 · 三维交错 RoPE** | 题面和答案中同一格共享行、列坐标。第三个坐标区分题面与答案，三个坐标交替分配给旋转通道对。 |
| **训练 · 逐格加噪** | 为答案区的 81 个数字分别独立均匀抽取时间，按 FLM 噪声表混入高斯噪声。模型看到整盘，用交叉熵学习预测每格的最终数字。 |
| **推理 · 置信度调度** | 每轮并行预测 81 个位置，用各自的最大分类概率决定前进幅度。到达终点的格子写入预测数字，供其他格子继续推理。 |

以同一步的两个格子为例，最大概率为 **99%** 时，调度器建议走完剩余混合距离的 **10%**。达到 **99.9%** 时，可以直接定格。全局进度下限保证最迟在第 180 步结束。[调度公式](docs/method.md#推理) · [实现代码](src/sudoku_flm/token_time.py)

## 整盘准确率

| 难度 | [论文 FLM](https://arxiv.org/abs/2605.11125) | 自跑 FLM | 逐格动态 FLM | 相对自跑提升 |
|---|---:|---:|---:|---:|
| Easy | 94.20% | 95.55% | **95.85%** | +0.30 个百分点 |
| Medium | 82.70% | 80.80% | **94.20%** | +13.40 个百分点 |
| Hard | 44.50% | 49.45% | **81.10%** | +31.65 个百分点 |

每档从头训练 20,000 步，有效批量 256。正式评测每档 2,000 题，每题生成一次，180 次前向，整盘完全匹配才计对。

Hard 多解对 **633 题**。Easy 仅多解对 6 题，固定线索版在该档表现最好（98.40%）。表中独立均匀版是看到预登记分层版 Hard 成绩后追加的对照。[全部对照与开销](SUBMISSION.md) · [逐题分析](docs/order.md)

<details>
<summary>展开查看三档开发集的定格速度与步数分布</summary>

![三档开发题在不同前向步数的累计定格比例及平均定格步](docs/completion.svg)

开发集每档 1,000 题。第 10 步时，Hard 有 82.9% 的棋盘已全部定格，包含答错的题。实验仍跑满 180 步，实际 GPU 加速尚未验证。[步数分布](docs/probability.svg) · [逐步统计](experiments/rho-dev/completion.csv)

</details>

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
