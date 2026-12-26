# 复现与核验

## 选择复现路径

| 目的 | 所需材料 | 入口 |
|---|---|---|
| 复核 15 组正式分数 | v1.5 起的完整 ZIP、Python 3.12 | [快速核分](#快速核分) |
| 验证数据和一次模型更新 | 源码、uv、CPU | [本地小样本验证](#本地小样本验证) |
| 从头训练 | 源码、Linux、NVIDIA GPU | [准备训练环境](#准备训练环境) |
| 核对全部划分和开发集统计 | 完整 ZIP、基准数据 | [完整审计](#完整审计) |

## 快速核分

解压 [sudoku-flm-task2.zip](https://github.com/ptan853/sudoku-flm/releases/latest/download/sudoku-flm-task2.zip)，保留内层 `audit.zip`，从解压根目录运行以下命令。无需安装依赖或登录 GitHub。

```bash
python verify.py
```

脚本核对附件摘要和三档验证集的冻结哈希，逐题检查 89 个位置，再对照结果 JSON 和仓库 CSV。每档输出五行，`time-max` 对应独立动态版，应分别得到 1,917、1,884、1,622 题。这个步骤检查已保存的预测，不调用模型。审计包只附生成的正式评测题与标准解作为核分参照，存放在 `outputs/references/`，训练程序只读取 `data/benchmark/`。

## 本地小样本验证

从 Git 克隆时执行前两行。完整 ZIP 含固定版本的上游代码，直接从第三行开始。Windows 建议使用 WSL2。所有命令均在项目根目录执行。

```bash
git clone --recurse-submodules https://github.com/ptan853/sudoku-flm.git
cd sudoku-flm
uv sync --locked --group probe
uv run --locked --group probe pytest -q
uv run --locked --group probe sudoku-data generate --profile smoke
uv run --locked --group probe sudoku-data check --profile smoke
```

已有数据时跳过 generate。小样本每档 4 道训练、2 道开发、2 道评测。上面的 pytest 已包含 [CPU 端到端测试](../tests/test_cpu_pipeline.py)，用冻结清单核对上游源码，在 Hard 上执行一次更新和 180 次前向。只运行该项可用 `uv run --locked --group probe pytest -q tests/test_cpu_pipeline.py`。仅 Git 克隆版可额外运行 `uv run --locked --group probe python -m sudoku_flm.probe`，通过子模块提交号核对版本并写入 `outputs/probe.json`。完整训练前使用独立工作区，避免审计包的历史输出干扰训练。

## 环境版本

v1.8 增加了可选的 `inference` 组和 `sudoku-solve` 命令。已有依赖的锁定记录、训练代码和正式评测配置均未改变。当前校验清单更新了 `pyproject.toml`、`uv.lock` 的摘要和两处引用它们的清单摘要。原始文件和校验清单保留在 [v1.7 源码](https://github.com/ptan853/sudoku-flm/tree/44f87f2b1ec7cc5eec6ccab82e91539f3bc01773) 和 [v1.7 完整包](https://github.com/ptan853/sudoku-flm/releases/tag/task2-v1.7) 中。训练仍用 GPU 清单中的 safetensors 0.5.2，单题推理沿用 0.5.3。

## 准备训练环境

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

可先运行小样本训练检查显存与日志，需预先生成 smoke 数据。

```bash
python -m sudoku_flm.train --profile smoke --run preflight --difficulty easy --steps 200 --dev-every 100 --save-every 100 --hourly-cny 2.68
tensorboard --logdir outputs --host 127.0.0.1 --port 6006
```

## 训练及单次正式评测

### 只训练推荐版

以下命令直接调用原入口。单卡逐档独立训练，保持与记录一致的保存频率，无需先跑其他对照。运行前确认三档输出目录为空，单价只影响费用记录。

```bash
set -e
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
sha256sum --quiet -c experiments/time-max/source.sha256
for d in hard medium easy; do
    cmp "data/benchmark/$d/manifest.json" "experiments/formal-v1/$d.manifest.json"
    interval=10000
    if [ "$d" = hard ]; then interval=5000; fi
    python experiments/time-max/entry.py train --profile benchmark --difficulty "$d" --steps 20000 --micro-batch 256 --dev-size 64 --dev-every 1000 --log-every 10 --save-every "$interval" --hourly-cny 2.68
    python experiments/time-max/entry.py eval --difficulty "$d"
done
```

### 按原研究顺序复训两版

选择本节或上一节，避免重复运行。

预登记的分层主实验只需要下列第一条命令。复现最终推荐的独立版时，按下面四条顺序执行，最后一条会等待分层队列的完成标记。第二组是追加对照，按真实实验顺序复用独立版 Hard 的最终权重。请在独立输出目录或干净副本中复现，保留已有正式结果。独立版 Hard 的训练和开发集评估已完成时，不必再跑第二条。

```bash
bash experiments/time-strat/run.sh
bash experiments/time-max/run.sh
python experiments/time-max/entry.py eval --difficulty hard
bash experiments/time-max/extend.sh
```

两套输出分别位于 `outputs/benchmark/time-strat` 和 `outputs/benchmark/time-max`。extend.sh 等待主实验完成后才开始补训 Medium 和 Easy。需要导出分层权重时，分别对三个难度运行 `python experiments/time-strat/export.py hard` 并替换难度参数。

[自跑 FLM](../experiments/repro-v1/README.md)与[早期三维位置消融](../experiments/formal-v1/README.md)另有独立复现入口。[冻结协议](../experiments/time-strat/README.md)记录了计分口径。队列脚本用于有 GPU 的 Linux 环境。报告结果以每档 validation 下的 result.json 与 predictions.json 为准。

## 完整审计

使用独立的解压目录，先按本地验证步骤安装 uv 环境。单独生成全部基准数据以核对训练集、开发集和正式集。已有数据时跳过 generate。Linux 下可在生成命令后加 `--workers 12`，macOS 保留默认单进程，以下 sha256sum 在 macOS 可替换为 `shasum -a 256`。仅核对分数无需权重、CUDA 或重复生成答案。附件包含 15 组正式预测、配置、指标和摘要，另含 21 组开发集步长实验的逐题输出。模型权重、身份信息和支付记录不放入附件。

```bash
unzip -n audit.zip
uv run --locked --group probe sudoku-data generate --profile benchmark
uv run --locked --group probe sudoku-data check --profile benchmark
sha256sum --quiet -c outputs/submission.sha256
uv run --locked --group probe python experiments/formal-v1/audit.py
uv run --locked --group probe python experiments/time-strat/audit.py
uv run --locked --group probe python experiments/time-strat/audit.py --uniform
uv run --locked --group probe python experiments/time-max/paired.py
uv run --locked --group probe python experiments/rho-dev/report.py
uv run --locked --group probe python experiments/time-strat/report.py
uv run --locked --group probe python experiments/time-strat/order.py
uv run --locked --group probe python experiments/time-strat/web.py
```

审计脚本逐题检查编号、模型输出与标准解，核对数据摘要、题数、步数和推理种子。开发集结果另存，不能代替正式分数。比较两版训练曲线时，预览在计算开发损失之后才抽初始噪声，两种抽样方式消耗的随机数不同。正式评测单独重设种子。

## 阅读与导出报告

用浏览器直接打开 `docs/report.html`，无需服务器。第 5.4 节展示定格步数的概率分布，第 5.5 节可拖动步数查看三档累计定格率。运行 `experiments/rho-dev/report.py` 从开发集轨迹生成 completion.csv，再运行 `experiments/time-strat/web.py` 制图。第 3.1 节可拖动置信度滑块，打印时保留三组固定示例。点击“打印 / PDF”可另存为 A4，建议启用背景图形并关闭浏览器页眉页脚。

编辑正文时修改 `experiments/time-strat/layout.html`。完成上面的成绩复核后，从仓库根目录运行 `python experiments/time-strat/web.py`，将 docs/report.md 中的正式表格、逐题样例和曲线嵌入独立 HTML。可选运行 `uv run --locked --group probe --with matplotlib==3.10.3 python experiments/time-strat/curves.py` 重画曲线，随后重新生成 HTML。已安装 Node.js、Playwright 和 Chrome 时，执行 `node experiments/time-strat/print.cjs` 可检查移动端与打印分页并导出 `docs/sudoku-flm.pdf`。导出时使用系统中文字体，字体差异可能影响分页。

## 数据隔离核查

按冻结清单核验三档的 9 个数据文件，共 153,000 条记录。逐条将 input_ids 的前 91 位作为题面键、剩余 89 位作为终盘键。对各文件的键集合两两求交集，训练、开发、正式三个划分之间均无完全相同的题面或终盘，跨难度也成立。检查未将数独的数字置换或行列对称变换归为同一道题。

同一划分内，三档难度共用终盘，训练、开发和正式分别共用 48,000、1,000、2,000 个终盘。分档独立训练与计分，不能将三档汇总解释为 6,000 个独立测试终盘。

[正式评测](../src/sudoku_flm/final_eval.py)只传入前 91 位，生成后取剩余位置比对。两种[动态调度](../src/sudoku_flm/token_time.py)都从高斯噪声开始预测 81 个答案数字，只把分隔符固定为已知格式。训练时使用带噪标注，推理步长只依赖模型输出、当前状态和预设时间表。开发集用于方法选择，独立均匀版的正式比较属于看到分层版 Hard 结果后追加的分析。

## 定格顺序分析

在完整开发数据和审计包已恢复后运行 `python experiments/time-strat/order.py`。该脚本重算同盘比较与三档错格统计，更新用于网页版的 order-example.json。运行 `python experiments/time-strat/web.py` 后，第 3.3 节可拖动滑块查看第 1 至 12 步，打印时展示第 3 步。

## 交付文件

在 GitHub Release 下载 `sudoku-flm-task2.zip`，解压后从 `SUBMISSION.md` 开始阅读。此文件包含上游源码、报告和单独封装的 audit.zip。GitHub 自动生成的 Source code 压缩包不包含子模块和实验附件。在 Linux 下可执行 `sha256sum --quiet -c SHA256SUMS` 核对文件。

维护者重新打包时，在含有原始评测输出的干净 Git 工作区依次执行 `python experiments/time-strat/bundle.py` 和 `python experiments/time-strat/release.py`。打包器只纳入受版本控制的项目文件、固定版本上游文件和指定的审计包。
