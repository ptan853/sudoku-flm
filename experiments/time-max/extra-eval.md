# 追加 Hard 正式集对照

2026-12-25，在已知分层版 Hard 正式结果和两版开发集结果后，追加独立均匀抽样版的同题比较。主实验仍为 fd2d500 固定的三档分层模型。本对照使用已训练的 time-max 单头 Hard 第 20,000 步 EMA，不修改模型，不筛选权重。固定检查点 SHA-256 为 902afa9ed61737f49f155639c53ceea7ef08fe41df83c9909976e0f33abf040b。

沿用冻结的 validation 文件、种子 1、batch 64、180 次前向、最大概率调度和整盘 89 token 全匹配。每题一次。仅在没有已有正式成绩时运行，命令为 `python experiments/time-max/entry.py eval --difficulty hard`。此对照属于事后分析。
