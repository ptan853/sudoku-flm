# 正式对照实验 v1

2026-12-25 在读取两组正式分数前锁定。K 为主方案，R 为独立消融。两组全量报告，不根据 validation 改方案、重选检查点或挑种子。

- R 保留答案区全加噪与 89 个位置的 CE，将原一维坐标替换为行、列、题面身份三轴交替 RoPE。假设同一格的空间对齐及题面身份信息有助于利用线索。与自跑 FLM 的差支持或挑战此假设，但无法单独分离每条轴的贡献。
- K 在 R 上只加噪原空格，只对这些位置计算 CE，采样时从初始化到解码始终保留题面已知数字和分隔符。假设减少已知格的重复生成能提高整盘准确率。K 对 R 是主要增量比较，同时包含加噪、损失掩码和采样投影的变化。
- 复用 repro-v1 的三档 FLM 正式结果，分列论文表 1。每档 48,000 道训练题与 2,000 道 validation，种子 42，独立开发集种子 1000000。每组每档独立从头训练 20,000 步，有效批量 256，训练种子 1。固定第 20,000 步 EMA。8 层、512 维、8 头，原时间 LUT、学习率、预热及优化器均不变。
- 两份 Hard 模型已在相同协议下分别从头完成训练，只做首次正式评测。其检查点 SHA-256 见 run.sh。Easy 与 Medium 新训练四个模型。统一用种子 1、批量 64、Euler 180 次前向、每题单次生成。主指标比较全部 89 个答案 token。用同题的正确性差做配对比较。不另加规则求解、重新采样或投票。
- 主要判断依据为每档 K 与自跑 FLM 的准确率差，同时按题目要求报告 K 和 R 相对论文 FLM 的百分点差。若仅部分难度提升，按实际难度报告。训练仅一个种子，不能用题目重采样量化训练波动。

从项目根目录运行。先准备 README 指定的环境、数据、冻结的基线和 Hard 检查点。云端运行 `bash experiments/formal-v1/run.sh`。脚本会跳过已有正式结果，意外中断后从已存批次及 RNG 状态恢复评测。未保存到首个检查点的训练中断需要单独处理。训练曲线、成本和逐题结果在 outputs/benchmark 下对应目录。按单卡每小时 2.68 元记录计算估价，实际账单另列。

## 从空目录复现实验

在 Linux 工作区按[复现指南](../../docs/reproduce.md)初始化子模块、配置 CUDA 环境并激活，安装 safetensors 0.5.2。以下是重新训练的通用入口。新运行请使用空的输出目录。全套共九次训练。已有基线时可跳过基线脚本。

```bash
uv pip install safetensors==0.5.2
sudoku-data generate --profile benchmark
sudoku-data check --profile benchmark
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
bash experiments/repro-v1/run.sh
for d in easy medium hard; do
  for tag in R K; do
    python experiments/formal-v1/entry.py train "$tag" "$d" \
      --profile benchmark --steps 20000 --micro-batch 256 --hourly-cny 2.68
    python experiments/formal-v1/entry.py eval "$tag" "$d"
  done
done
```

本次实际使用的 [run.sh](run.sh) 还包含平台激活脚本、两个已训练 Hard 检查点的指纹和备份步骤，适用于恢复原实验。独立复训会产生新检查点指纹，不应套用原始指纹。R 与 K 分别使用 rope-v1、rope-blank 运行目录，输出存放在 outputs/benchmark 下。

## 核对存档

只需核对原始分数时，在干净工作区生成同一数据集后解压本地附件 evidence.zip，保持路径相对仓库根目录。附件包含九组预测、配置、逐步日志和校验清单。权重单独保存。核对命令如下。

```bash
shasum -a 256 -c outputs/formal-v1/evidence.sha256
uv run --locked --group probe python experiments/formal-v1/audit.py
uv run --locked --group probe python experiments/formal-v1/errors.py
uv run --locked --group probe python experiments/formal-v1/examples.py
uv run --locked --group probe --with matplotlib python experiments/formal-v1/plot.py
```

本地补齐六份 EMA、Hard 的原始权重收据后，运行 `uv run --group probe --with safetensors==0.5.2 python experiments/formal-v1/verify.py` 检查摘要、模型结构和数值有限性。
