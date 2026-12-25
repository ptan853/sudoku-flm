# 时间抽样对照设计

本地已验证采样分布，尚未进行训练。沿用 [time-v1](../time-v1/entry.py) 的架构、正确率头、损失、步长和 EMA，每盘先抽一个全局时间 u，再为每个待生成数字独立采样 Beta(1/(1-u), 1/u)。给定 u 的均值为 u，方差为 [u(1-u)]² / [1+u(1-u)]。早期和晚期各格比较接近，中间阶段差异更大。

抽样方式参考 [TTCD 算法 1](https://arxiv.org/pdf/2607.14106#page=5)。本项目在 LUT 之前抽样，沿用 one-hot 终点和 FLM 的非线性时间映射，与论文的连续嵌入插值有区别。该方法会同时改变每格的边际时间分布和格子间的时间相关性，不能用一轮实验区分二者。

用独立目录从头训练，在项目根目录的 GPU 环境执行以下命令。

```bash
python experiments/time-beta/entry.py --profile benchmark --run time-beta --difficulty hard --steps 20000 --hourly-cny 2.68
```
