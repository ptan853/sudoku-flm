"""Render the board-level empirical PMF and CDF from the archived dev histograms."""

import csv
import json
from math import log1p
from pathlib import Path
from statistics import median

COLORS = {
    "Easy": "#087963",
    "Medium": "#314ecd",
    "Hard": "#be4818",
    "固定 180 步": "#596579",
}


def render():
    with Path("experiments/rho-dev/completion.csv").open() as fp:
        records = list(csv.DictReader(fp))
    assert [int(r["step"]) for r in records] == list(range(1, 181))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 514" role="img" aria-label="三档开发题的累计定格比例及单题平均定格步" style="font:16px Arial,PingFang SC,sans-serif;background:white;color:#182641">'
    ]

    def text(x, y, s, anchor="start", color="#182641", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
        )

    def line(x, y, a, b, color="#dce2ec", width=1, dash="none"):
        parts.append(
            f'<path d="M{x} {y} L{a} {b}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def xval(t):
        return round(70 + 715 * log1p(t) / log1p(180), 2)

    text(12, 24, "整盘累计定格比例", weight=700)
    for i, (name, color) in enumerate(COLORS.items()):
        x = [265, 380, 518, 623][i]
        line(x, 18, x + 29, 18, color, 4, "6 4" if i == 3 else "none")
        text(x + 36, 24, name, color=color, weight=600)
    for pct in range(0, 101, 20):
        y = 282 - 2.3 * pct
        line(70, y, 785, y)
        text(58, y + 5, f"{pct}%", "end")
    for t in [0, 1, 2, 3, 5, 10, 20, 40, 80, 180]:
        x = xval(t)
        line(x, 52, x, 282, "#e1e6ee")
        text(x, 304, t, "middle")
    text(428, 329, "前向步数（对数刻度，放大前 10 步）", "middle")
    text(12, 362, "单题平均定格步  /  固定步数参照", weight=700)
    text(785, 362, "Dev · 每档 1,000 题 · ρ = 0.001", "end")
    series = {}
    stats = []
    for i, (name, color) in enumerate(COLORS.items()):
        counts = (
            [int(r[name.lower()]) for r in records] if i < 3 else [0] * 179 + [1000]
        )
        assert sum(counts) == 1000 and min(counts) >= 0
        cdf = [0]
        points = ["M70 282"]
        for t, n in enumerate(counts, 1):
            cdf.append(cdf[-1] + n)
            if n:
                points.append(f"H{xval(t)} V{282 - 0.23 * cdf[-1]:.2f}")
        series[name] = cdf
        dash = 'stroke-dasharray="7 5"' if i == 3 else ""
        parts.append(
            f'<path d="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3.3" {dash}/>'
        )
        mean = sum((t + 1) * n for t, n in enumerate(counts)) / 1000
        y = 390 + 34 * i
        text(114, y + 5, name, "end", color, 600)
        line(130, y, 704, y, "#eef1f7", 14)
        end = 130 + 574 * mean / 180
        line(130, y, end, y, color, 14)
        text(
            end + 10, y + 5, f"{mean:.2f}" if i < 3 else "180", color=color, weight=700
        )
        if i < 3:
            mid = median([t for t, n in enumerate(counts, 1) for _ in range(n)])
            stats.append(
                f"<tr><td>{name}</td><td>{mid:g}</td><td>{cdf[5] / 10:.1f}%</td><td>{cdf[10] / 10:.1f}%</td><td>{counts[-1] / 10:.1f}%</td><td>{1 - mean / 180:.1%}</td></tr>"
            )
    parts.append("</svg>")
    svg = "".join(parts)
    Path("docs/completion.svg").write_text(svg + "\n")
    # Reuse the same text and line helpers for the grouped probability chart.
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 956 574" role="img" aria-label="三档开发题整盘定格步数的概率分布" style="font:16px Arial,PingFang SC,sans-serif;background:white">'
    ]
    for i, name in enumerate(("Easy", "Medium", "Hard")):
        color = COLORS[name]
        y = 158 + i * 174
        cdf = series[name]
        freq = [b - a for a, b in zip(cdf, cdf[1:])]
        bins = freq[:10] + [sum(freq[10:-1]), freq[-1]]
        assert sum(bins) == 1000
        text(2, y - 80, name, color=color, weight=700)
        text(2, y - 53, f"峰值在第 {freq.index(max(freq)) + 1} 步", color=color)
        parts.append(
            f'<rect x="791" y="{y - 151}" width="164" height="160" rx="8" fill="#f1f4fa"/>'
        )
        for g in (0, 25, 50):
            text(146, y - g * 2.6 + 5, f"{g}%", "end")
            line(158, y - g * 2.6, 948, y - g * 2.6)
        for j, count in enumerate(bins):
            x = 186 + 62 * j if j < 10 else 834 + 80 * (j - 10)
            h = count * 0.26
            label = str(j + 1) if j < 10 else ("11–179" if j == 10 else "180")
            parts.append(
                f'<rect x="{x - 19}" y="{y - h}" width="38" height="{h}" rx="3" fill="{color}"><title>{name} · 第 {label} 步 · {count} 题</title></rect>'
            )
            if count:
                text(x, y - h - 7, f"{count / 10:.1f}%", "middle", color, 600)
            if i == 2:
                text(x, y + 29, label, "middle")
    text(550, 566, "最后一格定格的前向步数", "middle")
    parts.append("</svg>")
    pmf = "".join(parts)
    Path("docs/probability.svg").write_text(pmf + "\n")
    return svg, "".join(stats), json.dumps(series, ensure_ascii=False), pmf
