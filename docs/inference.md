# 用训练好的模型求解数独

在[项目根目录](../README.md#直接求解)运行。完整提交包已包含上游代码，Git 克隆版需要执行 `git submodule update --init --recursive`。使用 Python 3.12 和 uv。推理依赖组 `inference` 复用 `probe` 并锁定 `safetensors==0.5.3`，无需 Lightning、FlashAttention 或训练数据。

## 运行示例

```bash
uv run --locked --group inference sudoku-solve --example
```

也可以执行一次 `uv sync --locked --group inference`，激活虚拟环境后直接用 `sudoku-solve --example`。原有的 `python solve.py` 入口仍可用。训练环境另有 GPU 依赖，请在单独的环境中运行推理，避免同步时移除训练包。

## 选择模型

| 模型 | 训练时的提示数 | 正式整盘准确率 | 下载最后一步 EMA |
|---|---:|---:|---|
| easy | 40 | 95.85% | [easy.safetensors](https://github.com/ptan853/sudoku-flm/releases/download/models-v1/easy.safetensors) |
| medium | 35 | 94.20% | [medium.safetensors](https://github.com/ptan853/sudoku-flm/releases/download/models-v1/medium.safetensors) |
| hard（默认） | 30 | 81.10% | [hard.safetensors](https://github.com/ptan853/sudoku-flm/releases/download/models-v1/hard.safetensors) |

三个模型均为 time-max 独立时间版，各自从头训练 20,000 步。准确率对应各自的 2,000 题正式集。提示数仅供选型参考，其他题型的正确率未验证。文件每份约 109 MiB，仅包含推理参数。[核对 SHA-256](https://github.com/ptan853/sudoku-flm/releases/download/models-v1/SHA256SUMS)

## 输入自己的题目

```bash
uv run --locked --group inference sudoku-solve --model hard --puzzle "006040002 230006080 090100504 000000290 001739048 900064700 060051000 302600000 000002000"
```

示例与 `--example` 同题。按行输入，空白字符会被忽略。用 `--model easy` 或 `--model medium` 切换权重。默认随机种子为 1，可用 `--seed 42` 修改。`--device auto` 优先选择支持 BF16 的 CUDA，其次是 Apple MPS，最后是 CPU。遇到加速后端兼容问题可指定 `--device cpu`。

一次调用只生成一次，固定执行 180 次前向，调度参数 ρ 为 0.001。定格步表示位置到达终点的轮次。终端显示最后一格的定格步和采样耗时，耗时不含下载与建模。单题工具统一在 CPU 生成初始噪声，再交给所选设备推理。各后端浮点精度仍可能影响结果。示例的单题噪声与批量评测中的噪声可能不同，不能据此逐帧复刻报告中的动图。

加 `--json` 可读取按行展开的 `puzzle`、`prediction`、81 个位置的 `finish`、`valid`、`error` 和运行参数。退出码 0 表示满足全部线索和行、列、宫规则，1 表示预测无效，2 表示输入或运行错误。程序不搜索、不修复、不重试，也不证明题目有唯一解。正式评测另按标准答案逐项核对。

## 缓存与离线运行

首次使用仅下载所选文件至 `~/.cache/sudoku-flm/models-v1/`，可用 `--cache` 指定其他目录。每次加载前核对 SHA-256。校验失败时检查是否选错模型或重新下载对应文件。

预先安装依赖并下载对应文件后，可完全离线启动。以下示例假设权重在项目根目录。

```bash
uv run --offline --locked --group inference sudoku-solve --example --weights hard.safetensors --device cpu --json
```

[原始训练与评测](reproduce.md) · [推理入口](../src/sudoku_flm/solve.py) · [动态采样器](../src/sudoku_flm/token_time.py)
