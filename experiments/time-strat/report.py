"""Rebuild the report score table and paired Hard examples from verified local artifacts."""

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
    "**三档正式结果与开销**",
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
p = Path("docs/report.md")
text = p.read_text()
start, end = "<!-- scores -->", "<!-- /scores -->"
if text.count(start) != 1 or text.count(end) != 1:
    raise ValueError("Expected one score block in docs/report.md")
p.write_text(text.split(start)[0] + "\n".join(header) + text.split(end)[1])
