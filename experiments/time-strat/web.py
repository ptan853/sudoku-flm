"""Build the self-contained report using the audited README and paired examples."""

import base64
import re
from pathlib import Path

root = Path("docs")
s = Path(__file__).with_name("layout.html").read_text()
groups = (
    Path("README.md")
    .read_text()
    .split("<!-- scores -->")[1]
    .split("<!-- /scores -->")[0]
)
blocks = [p for p in groups.split("\n\n") if p.startswith("|")]
assert len(blocks) == 2
scores = []
for j, block in enumerate(blocks):
    rows = [
        [x.strip().rstrip("%") for x in r.split("|")[1:-1]]
        for r in block.splitlines()[2:]
    ]
    if not j:
        scores = rows
    titles = (
        ["难度", "论文 FLM", "自跑 FLM", "三维位置", "固定线索", "分层动态", "独立动态"]
        if not j
        else ["难度", "抽样", "答对数", "相对论文", "相对自跑", "训练", "评测"]
    )
    t = (
        '<div class="wide"><table><tr>'
        + "".join(f"<th>{x}</th>" for x in titles)
        + "</tr>"
    )
    for row in rows:
        assert len(row) == len(titles)
        t += "<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>"
    s = s.replace(f"@t{8 + j}", t + "</table></div>")
s = s.replace(
    "@draft", "部分评测尚未完成，本版为工作稿。" if "待评测" in groups else ""
)
delta = [f"{r[0]} {float(r[5]) - float(r[2]):+.2f}" for r in scores if r[5] != "待评测"]
s = s.replace(
    "@compare",
    "<b>与自跑 FLM 相比</b>　分层动态版的整盘准确率变化为"
    + "、".join(delta)
    + " 个百分点。不同难度的绝对收益相差较大。",
)
examples = Path("docs/examples.md").read_text().split("```text\n")[1:]
for token, idx, col in [("2s", 0, 3), ("177a", 1, 1), ("177s", 1, 3), ("177u", 1, 4)]:
    rows = [line.split() for line in examples[idx].splitlines()[1:10]]
    grid = '<div class="grid">'
    for row in rows:
        for a, b, c in zip(row[0], row[1], row[col], strict=True):
            kind = "err" if b != c else "given" if a != "." else ""
            grid += f'<i class="{kind}">{c}</i>'
    s = s.replace("@board" + token, grid + "</div>")
s = s.replace(
    "@curve",
    '<img alt="Hard 训练损失和开发预览曲线" src="data:image/png;base64,'
    + base64.b64encode((root / "hard-curves.png").read_bytes()).decode()
    + '">',
)
s = s.replace(
    "@strip",
    "".join(
        f'<i style="background:{color}">{label}</i>'
        for label, color in (
            [("行", "#314ecd"), ("列", "#087963"), ("区", "#9c461d")] * 11
        )[:32]
    ),
)
for key, items in [("independent", ["22", "27", "72", "77"]), ("joint", ["27", "72"])]:
    s = s.replace(
        "@" + key,
        '<div class="strip">'
        + "".join(
            '<i style="background:'
            + ("#b53218" if x[0] == x[1] else "#314ecd")
            + '">'
            + x[0]
            + "　"
            + x[1]
            + "</i>"
            for x in items
        )
        + "</div>",
    )
for key, labels, values in [
    (
        "hardbars",
        ["论文 FLM", "自跑 FLM", "固定线索", "分层动态", "独立动态"],
        [44.5, 49.45, 58.2, 79.35, 81.1],
    ),
    ("earlybars", ["1 至 3 轮", "4 至 6 轮", "晚期或未解"], [97.45, 68.75, 40.32]),
    ("stepbars", ["c = 90%", "c = 99%", "c = 99.9%"], [1, 10, 100]),
    ("confbars", ["同步时间", "正确率头", "分类最大概率"], [29.8, 30.6, 83.6]),
]:
    out = ""
    for i, (label, v) in enumerate(zip(labels, values, strict=True)):
        color = (
            ["#77859e", "#52637f", "#52637f", "#314ecd", "#087963"][i]
            if key == "hardbars"
            else "#314ecd"
        )
        out += f'<div class="bar"><span>{label}</span><span class="track"><i style="width:{v}%;background:{color}"></i></span><b>{v:g}%</b></div>'
    s = s.replace("@" + key, out)
names = re.findall('<section data-name="(.*?)">', s)
assert len(names) == 10
menu = ""
for i, name in enumerate(names, 1):
    n = f"{i:02}"
    menu += f'<option value="s{n}">{n}　{name}</option>'
    s = s.replace(
        f'<section data-name="{name}">',
        f'<section id="s{n}"><header><b>数独研究　/　FLM</b><span>{n}　{name}</span></header>',
    )
    s = s.replace(
        "\n</section>",
        f"<footer><span>9 × 9 数独　/　非自回归生成</span><b>{n}　/　10</b></footer></section>",
        1,
    )
s = s.replace("@menu", menu)
assert set(re.findall(r"@[a-zA-Z0-9]+", s)) == {"@media", "@page"}
(root / "report.html").write_text(s)
