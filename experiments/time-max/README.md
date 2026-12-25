# 单头逐格时间 FLM

保留三维交错 RoPE，复用原有时间编码器和 12 类分类头。答案区 81 个数字独立采样时间，只训练分类交叉熵。推理时逐格取 softmax 最大值，按[同一调度公式](../time-v1/README.md)推进，固定参数为 0.001。所有格子共用 180 次前向。题面和分隔符在输入端保持干净。

## 单头实验结果

在 Hard 的 48,000 道训练题上从头训练 20,000 步，使用最终 EMA。Easy 和 Medium 没有重新训练或微调。每档使用独立开发集 1,000 题，推理种子 1，逐题单次生成，固定 180 次前向。整盘 81 个数字和 8 个分隔符全部一致才算正确。和 Hard 训练集相比，三档开发题的题面及完整解均无完全重复，未检查对称变换等价。

| 开发集 | 推理 | 整盘正确 | 已知数字出错题数 | 原空格出错题数 | 原空格错误数 |
|---|---|---:|---:|---:|---:|
| Easy | 最大概率 | 999/1,000 | 0 | 1 | 1/41,000 |
| Medium | 最大概率 | 964/1,000 | 0 | 36 | 423/46,000 |
| Hard | 最大概率 | 836/1,000 | 0 | 164 | 2,573/51,000 |
| Hard | 同步 | 298/1,000 | 60 | 702 | 10,264/51,000 |

[完整统计](dev.csv)按题计数，已知数字和原空格出错可重叠。单头 Hard 在两种调度下的逐题结果、定格步骤和保存的分类置信度与[双头实验](../time-v1/README.md)对应组完全一致。双头实验中正确率头的梯度与主干隔离。两次使用相同种子，无法据此判断跨训练种子的稳定性。训练预览使用 Hard 开发集前 64 题。单头动态版在后 500 题答对 421 题。

单卡 RTX 4090 训练约 1.329 卡时，四组推理合计约 141 秒，按 2.68 元每小时估算约 3.67 元。不含备份和空闲时间。

## 复现开发集实验

运行 `bash experiments/time-max/run.sh` 训练 Hard 并执行以上四组开发集评测。训练启动后、评测开始前加入了 Easy 和 Medium 跨难度评测，未改动训练代码。获得同一份结果包和权重后，使用 `python experiments/time-max/audit.py` 复算，使用 `python experiments/time-max/verify.py` 核对 EMA。

## 分档正式评测命令（未执行）

在已配置项目依赖和数据的 GPU 环境，从仓库根目录执行。每种难度单独训练，示例为 Hard。

```bash
sha256sum -c experiments/time-max/source.sha256
python experiments/time-max/entry.py train --profile benchmark --difficulty hard --steps 20000 --micro-batch 256 --dev-size 64 --dev-every 1000 --log-every 10 --save-every 5000 --hourly-cny 2.68
python experiments/time-max/entry.py eval --difficulty hard
```

正式评测使用最后一步 EMA，每题一次。输出保存在 `outputs/benchmark/time-max/hard/`。执行正式评测前先固定方案和评测协议。
