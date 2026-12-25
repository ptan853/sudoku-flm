"""Plot Hard training diagnostics. No formal data used."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
fig.subplots_adjust(top=0.75, bottom=0.22, wspace=0.22, left=0.07, right=0.97)
for folder, name, color in [
    ("time-max", "Independent uniform", "#16697a"),
    ("time-strat", "Stratified", "#bc5222"),
]:
    with Path("outputs/benchmark", folder, "hard", "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert int(rows[-1]["step"]) == 20000
    bins = np.array_split(
        [float(r["train/loss"]) for r in rows if int(r["step"]) % 10 == 0], 100
    )
    axes[0].semilogy(
        np.arange(1, 101) / 5,
        [np.mean(x) for x in bins],
        color=color,
        lw=1.6,
        label=name,
    )
    dev = [
        (int(r["step"]) / 1000, float(r["dev/exact_match"]))
        for r in rows
        if r["dev/exact_match"]
    ]
    axes[1].plot(*zip(*dev), color=color, lw=1.8, marker="o", ms=3)
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].set_ylim(-0.015, 1)
for ax, title in zip(
    axes, ["Training loss · 200-step bins", "64-puzzle dev preview · exact match"]
):
    ax.set_title(title, loc="left", fontsize=11, pad=10)
    ax.set_xlabel("Updates (thousands)")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(loc="upper right", bbox_to_anchor=(0.98, 0.98), ncols=2, frameon=False)
fig.text(0.07, 0.91, "Hard  /  Single-head FLM", fontsize=15, fontweight="bold")
fig.text(
    0.07,
    0.035,
    "Training diagnostics only. Both models use maximum-probability scheduling at inference.",
    fontsize=9,
    color="#435160",
)
fig.savefig("docs/hard-curves.png", dpi=155)
