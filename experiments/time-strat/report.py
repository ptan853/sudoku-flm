"""Rebuild the README score table and paired Hard examples from verified local artifacts."""

import csv
import json
from pathlib import Path
from audit import audit

base = Path("outputs/benchmark")
hard = [
    json.loads(s)["input_ids"]
    for s in Path("data/benchmark/hard/validation.jsonl").read_text().splitlines()
]


def answers(name):
    return json.loads((base / name / "hard/validation/predictions.json").read_text())


k, s, u = map(answers, ["rope-blank", "time-strat", "time-max"])


def board(tokens):
    return [
        "".join(str(x) if x else "." for x in tokens[i : i + 9])
        for i in range(0, 89, 10)
    ]


examples = [
    "# Hard 正式集逐题对照",
    "",
    "每类取文件顺序中第一道符合条件的题，编号从 0 开始。点号为空格，末列给出分层模型填错的格子。K 表示固定线索，S 表示逐格分层，U 表示独立均匀。仅保存了最终输出，不能据此断言哪一步发生了错误。",
    "",
]
for label, flags in [
    ("两种动态方法都解对，K 解错", (False, True, True)),
    ("K 解对，两种动态方法都解错", (True, False, False)),
    ("仅独立版解对", (False, False, True)),
    ("仅分层版解对", (False, True, False)),
]:
    i = next(
        j
        for j in range(len(hard))
        if tuple(a[j]["correct"] for a in (k, s, u)) == flags
    )
    cols = [board(hard[i][1:90]), board(hard[i][91:])] + [
        board(a[i]["prediction"]) for a in (k, s, u)
    ]
    examples.extend(
        [
            f"## {label}（第 {i} 号）",
            "",
            "```text",
            "Puzzle      Solution    K           S           U           S errors",
        ]
    )
    for row in zip(*cols):
        examples.append(
            "   ".join(row)
            + "   "
            + "".join("^" if a != b else "." for a, b in zip(row[1], row[3]))
        )
    examples.extend(["```", ""])
Path("docs/examples.md").write_text("\n".join(examples))
header = [
    "<!-- scores -->",
    "## 当前正式结果",
    "",
    "每档独立从头训练。每个模型 28,559,116 个参数，单卡 RTX 4090，20,000 次更新，有效批量 256，最后一步 EMA，每题 180 次前向、单次整盘精确匹配。论文列取表 1，各实测列每档 2,000 道。",
    "",
    "| 难度 | 论文 FLM | 自跑 FLM | 三维 RoPE | 三维加固定线索 | 分层动态（预登记） | 独立动态（推荐） |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
details = [
    "| 难度 | 动态版 | 正确数 | 比论文高（百分点） | 比自跑高（百分点） | 训练卡时 | 评测卡时 |",
    "|---|---|---:|---:|---:|---:|---:|",
]
with Path("experiments/formal-v1/results.csv").open() as f:
    prior = {(r["difficulty"], r["model"]): r for r in csv.DictReader(f)}
for d in ("easy", "medium", "hard"):
    vals = [d.title(), prior[d, "FLM"]["paper"] + "%"] + [
        f"{float(prior[d, m]['accuracy']):.2f}%" for m in ("FLM", "R", "K")
    ]
    for name, tag in [("time-strat", "分层"), ("time-max", "独立")]:
        if not (base / name / d / "validation/result.json").exists():
            vals.append("待评测")
            continue
        r = audit(d, name)
        vals.append(f"{r['correct_pct']:.2f}%")
        details.append(
            f"| {d.title()} | {tag} | {r['correct']} | {r['delta_paper']:+.2f} | {r['FLM_delta_pp']:+.2f} | {r['train_hours']:.3f} | {r['eval_hours']:.3f} |"
        )
    header.append("| " + " | ".join(vals) + " |")
header += (
    [""]
    + details
    + [
        "",
        "卡时按进程计。独立版 Hard 的追加评测与分层版 Medium 的训练共享同一张卡，不能将重叠时间重复计费。分层主实验在启动前锁定。独立版正式评测在看到分层版 Hard 成绩后追加，按完整系列报告。",
        "<!-- /scores -->",
    ]
)
p = Path("README.md")
text = p.read_text()
if "<!-- scores -->" not in text:
    intro = """**核心问题**　数独中有些格子只看题面就能确定，另一些需要更多上下文。我们让每格有独立的连续时间，用分类最大概率决定每一步前进的距离。高置信格子到达终点后，后续轮次可以使用它们作为上下文。

**最终推荐方案**　逐格独立均匀时间训练、三维交错 RoPE 与最大概率调度。Hard 答对 1,622/2,000 道（81.10%），比自跑 FLM 多 633 道。Medium 为 94.20%，Easy 为 95.85%。独立版在三档均优于分层版，Easy 仍由固定线索版领先。独立版正式评测为追加对照，分层版为预登记主实验。

[方法与证据](docs/method.md) · [复现与核验](docs/reproduce.md) · [逐题样例](docs/examples.md) · [分层冻结方案](experiments/time-strat/README.md) · [独立追加方案](experiments/time-max/extension.md)

<!-- scores -->
<!-- /scores -->

"""
    text = (
        text.replace("## 1. 任务目标", intro + "## 1. 任务目标")
        .replace("主方案 K 采用", "早期对照 K 采用")
        .replace("## 7. 正式结果", "## 7. 早期正式对照详情")
        .replace(
            "## 5. 改进方法",
            "## 5. 改进方法\n\n最终推荐方案采用三维交错 RoPE、逐格独立均匀时间训练与最大概率调度。答案区 81 个数字均加噪并预测。详见[数学定义与消融](docs/method.md)、[模型入口](experiments/time-max/entry.py)、[调度实现](src/sudoku_flm/token_time.py)。",
        )
    )
p.write_text(
    text.split("<!-- scores -->")[0]
    + "\n".join(header)
    + text.split("<!-- /scores -->")[1]
)
