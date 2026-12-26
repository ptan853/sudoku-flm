# 复现与核验

## 从干净仓库开始

在 Linux x86_64、Python 3.12、支持 BF16 的 NVIDIA GPU 环境中，从项目根目录执行。使用 Git 克隆时先初始化上游子模块。源码压缩包已包含上游文件，解压后跳过第一行。GPU 依赖含特定 PyTorch 版本的 FlashAttention wheel，按 [GPU 环境清单](../configs/gpu-requirements.txt) 安装。完整训练与仅复核已有成绩是两条独立路径。

```bash
git submodule update --init --recursive
uv sync --locked --group probe
uv pip install -r configs/gpu-requirements.txt
source environment/activate.sh
uv pip check
python -m pytest -q
sudoku-data generate --profile benchmark --workers 12
sudoku-data check --profile benchmark
sha256sum --quiet -c experiments/repro-v1/source.sha256
sha256sum --quiet -c experiments/time-strat/source.sha256
sha256sum --quiet -c experiments/time-max/extension.sha256
```

数据已存在时跳过 generate。准备好的环境直接激活，避免重新同步时移除额外安装的 GPU 包。仓库的激活脚本兼容标准 .venv，云端运行时使用已有环境的同名激活脚本。

## 训练及单次正式评测

预登记的分层主实验只需要下列第一条命令。复现最终推荐的独立版时，按下面四条顺序执行，最后一条会等待分层队列的完成标记。第二组是追加对照，按真实实验顺序复用独立版 Hard 的最终权重。请在独立输出目录或干净副本中复现，保留已有正式结果。独立版 Hard 的训练和开发集评估已完成时，不必再跑第二条。

```bash
bash experiments/time-strat/run.sh
bash experiments/time-max/run.sh
python experiments/time-max/entry.py eval --difficulty hard
bash experiments/time-max/extend.sh
```

两套输出分别位于 `outputs/benchmark/time-strat` 和 `outputs/benchmark/time-max`。extend.sh 等待主实验完成后才开始补训 Medium 和 Easy。需要导出分层权重时，分别对三个难度运行 `python experiments/time-strat/export.py hard` 并替换难度参数。

[自跑 FLM](../experiments/repro-v1/README.md)与[早期三维位置消融](../experiments/formal-v1/README.md)另有独立复现入口。[冻结协议](../experiments/time-strat/README.md)记录了计分口径。队列脚本用于有 GPU 的 Linux 环境。报告结果以每档 validation 下的 result.json 与 predictions.json 为准。

## 仅复核成绩

将 audit.zip 解压到项目根目录，保留 outputs 下的相对路径后，在有相同 benchmark 数据的仓库根目录执行。仅核对分数无需权重、CUDA 或重复生成答案。附件包含 15 组正式预测、配置、指标和摘要，另含 21 组开发集步长实验的逐题输出。模型权重、身份信息和支付记录不放入附件。

```bash
sha256sum --quiet -c outputs/submission.sha256
uv run --locked --group probe python experiments/formal-v1/audit.py
uv run --locked --group probe python experiments/time-strat/audit.py
uv run --locked --group probe python experiments/time-strat/audit.py --uniform
uv run --locked --group probe python experiments/time-max/paired.py
uv run --locked --group probe python experiments/rho-dev/report.py
uv run --locked --group probe python experiments/time-strat/report.py
uv run --locked --group probe --with matplotlib python experiments/time-strat/curves.py
```

审计脚本逐题检查编号、模型输出与标准解，核对数据摘要、题数、步数和推理种子。开发集结果另存，不能代替正式分数。比较两版训练曲线时，预览在计算开发损失之后才抽初始噪声，两种抽样方式消耗的随机数不同。正式评测单独重设种子。

## 阅读与导出报告

用浏览器直接打开 `docs/report.html`，无需服务器。第 5.4 节展示定格步数的概率分布，第 5.5 节可拖动步数查看三档累计定格率。运行 `experiments/rho-dev/report.py` 从开发集轨迹生成 completion.csv，再运行 `experiments/time-strat/web.py` 制图。第 3.1 节可拖动置信度滑块，打印时保留三组固定示例。点击“打印 / PDF”可另存为 A4，建议启用背景图形并关闭浏览器页眉页脚。

编辑正文时修改 `experiments/time-strat/layout.html`。完成上面的成绩复核后，从仓库根目录运行 `python experiments/time-strat/web.py`，将 README 中的正式表格、逐题样例和曲线嵌入独立 HTML。已安装 Node.js、Playwright 和 Chrome 时，执行 `node experiments/time-strat/print.cjs` 可检查移动端与打印分页并导出 `docs/sudoku-flm.pdf`。导出时使用系统中文字体，字体差异可能影响分页。

## 数据隔离核查

按冻结清单核验三档的 9 个数据文件，共 153,000 条记录。逐条将 input_ids 的前 91 位作为题面键、剩余 89 位作为终盘键。对各文件的键集合两两求交集，训练、开发、正式三个划分之间均无完全相同的题面或终盘，跨难度也成立。检查未将数独的数字置换或行列对称变换归为同一道题。

同一划分内，三档难度共用终盘，训练、开发和正式分别共用 48,000、1,000、2,000 个终盘。分档独立训练与计分，不能将三档汇总解释为 6,000 个独立测试终盘。

[正式评测](../src/sudoku_flm/final_eval.py)只传入前 91 位，生成后取剩余位置比对。两种[动态调度](../src/sudoku_flm/token_time.py)都从高斯噪声开始预测 81 个答案数字，只把分隔符固定为已知格式。训练时使用带噪标注，推理步长只依赖模型输出、当前状态和预设时间表。开发集用于方法选择，独立均匀版的正式比较属于看到分层版 Hard 结果后追加的分析。

## 定格顺序分析

在完整开发数据和审计包已恢复后运行 `python experiments/time-strat/order.py`。该脚本重算同盘比较与三档错格统计，更新用于网页版的 order-example.json。运行 `python experiments/time-strat/web.py` 后，第 3.3 节可拖动滑块查看第 1 至 12 步，打印时展示第 3 步。

## 交付文件

在 GitHub Release 下载 `sudoku-flm-task2.zip`，解压后从 `SUBMISSION.md` 开始阅读。此文件包含上游源码、报告和单独封装的 audit.zip。GitHub 自动生成的 Source code 压缩包不包含子模块和实验附件。在 Linux 下可执行 `sha256sum --quiet -c SHA256SUMS` 核对文件。

维护者重新打包时，在含有原始评测输出的干净 Git 工作区依次执行 `python experiments/time-strat/bundle.py` 和 `python experiments/time-strat/release.py`。打包器只纳入受版本控制的项目文件、固定版本上游文件和指定的审计包。
