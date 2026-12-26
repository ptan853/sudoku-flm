"""Recompute scores after all paired runs. No GPU required."""

import sys
import csv
import numpy as np
from run import archive, dev, digest, hashes, here, levels

sys.path.insert(0, str(here.parent / "error-v1"))
from analyze import cells, rounds  # noqa: E402


def summarize(d):
    x = dev(d)
    q, y = x[:, 1 + cells], x[:, 91 + cells]
    depth = rounds(q, y)
    base = None
    for rho in levels:
        with np.load(archive(d, rho)) as z:
            assert z["ema"].item() == hashes[d] and z["code"].item() == digest(
                here / "run.py"
            )
            assert z["rho"].item() == rho
            p, f = z["pred"], z["finish"]
            assert p.shape == (1000, 89) and f.shape == q.shape
            assert (p[:, 9::10] == 10).all() and f.min() >= 1 and f.max() <= 180
            if not rho:
                assert (f == 180).all()
            ok = (p == x[:, 91:]).all(1)
            wrong = p[:, cells] != y
            if base is None:
                assert rho == 0.001
                base = ok
                base_finish, base_wrong = f, wrong
                noise = z["noise"].item()
            assert z["noise"].item() == noise
            gain = int((ok & ~base).sum())
            loss = int((~ok & base).sum())
            row = dict(
                difficulty=d,
                rho=rho,
                correct=int(ok.sum()),
                em_pct=round(ok.mean() * 100, 2),
                gain=gain,
                loss=loss,
                delta_pp=(gain - loss) / 10,
                given_wrong=int((wrong & (q != 0)).any(1).sum()),
                blank_wrong=int((wrong & (q == 0)).sum()),
                seconds=round(z["seconds"].item(), 2),
            )
            for name, m in [
                ("given", q != 0),
                ("early", (depth >= 1) & (depth <= 3)),
                ("mid", (depth >= 4) & (depth <= 6)),
                ("late", (depth < 0) | (depth >= 7)),
            ]:
                row[name + "_mean_step"] = round(f[m].mean(), 3) if m.any() else ""
                row[name + "_cells"] = int(m.sum())
                later = m & (f > base_finish)
                row[name + "_later"] = int(later.sum())
                row[name + "_later_fixed"] = int((later & base_wrong & ~wrong).sum())
                row[name + "_later_lost"] = int((later & ~base_wrong & wrong).sum())
                row[name + "_wrong"] = int((m & wrong).sum())
                row[name + "_before180"] = int((m & (f < 180)).sum())
                row[name + "_wrong_before180"] = int((m & wrong & (f < 180)).sum())
            yield row


def discussion(rows):
    lines = [
        "# 风险偏好与逐格定格时间",
        "",
        "三档各 1,000 道开发题，同档共用权重与初始噪声。每格的步数是局部时间首次到达 1 的前向序号，整题仍执行 180 次前向。同步组标记为 0。详见[方案](README.md)与[完整统计](summary.csv)。",
        "",
        "逻辑早期、中期、晚期分别指第 1–3 轮、第 4–6 轮、第 7 轮及以后或规则未解的原空格。组别由题面决定，与模型输出无关。每组下表格内是平均定格步和最终错格数。",
    ]
    for d in hashes:
        group = sorted(
            (r for r in rows if r["difficulty"] == d), key=lambda r: r["rho"]
        )
        lines.extend(
            [
                "",
                "## " + d.title(),
                "",
                "| ρ | 整盘正确率 | 已知 | 早期 | 中期 | 晚期 |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in group:
            label = f"{row['rho']:.5f}".rstrip("0").rstrip(".")
            values = [label, f"{row['em_pct']:.1f}%"]
            for k in ("given", "early", "mid", "late"):
                values.append(f"{row[k + '_mean_step']:.2f} / {row[k + '_wrong']:,}")
            lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## 同一个格子推迟定格后的变化",
            "",
            "从原值 0.001 调至 0.0001。最后两列仅统计定格步变晚的格子。整盘内多个位置会相互影响，不能把这些差异都归因于该格多走了几步。",
            "",
            "| 题目 | 格子 | 总格数 | 推迟定格 | 错转对 | 对转错 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        if r["rho"] == 0.0001:
            for k, label in zip(
                ("given", "early", "mid", "late"), ("已知", "早期", "中期", "晚期")
            ):
                values = [r["difficulty"].title(), label]
                values.extend(
                    f"{r[k + '_' + v]:,}"
                    for v in ("cells", "later", "later_fixed", "later_lost")
                )
                lines.append("| " + " | ".join(values) + " |")
    (here / "discussion.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    rows = [row for d in hashes for row in summarize(d)]
    with (here / "summary.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    # One observation per puzzle, including incorrect predictions.
    hist = {}
    for d in hashes:
        with np.load(archive(d, 0.001)) as z:
            last = z["finish"].max(axis=1)
            hist[d] = np.bincount(last, minlength=181)
            assert hist[d][0] == 0 and hist[d].sum() == 1000
    with (here / "completion.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["step", *hashes])
        for t in range(1, 181):
            writer.writerow([t, *(hist[d][t] for d in hashes)])
    discussion(rows)
    for r in rows:
        print(r["difficulty"], r["rho"], r["em_pct"], r["delta_pp"])
