"""Compare all models at the same update budget."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from audit import here, raw, names

fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey="row")
fig.subplots_adjust(
    left=0.085, right=0.975, top=0.8, bottom=0.15, wspace=0.12, hspace=0.19
)
fig.text(
    0.085,
    0.93,
    "Sudoku    /    Training dynamics",
    fontsize=18,
    weight="bold",
    color="#172f49",
)
fig.text(
    0.085,
    0.87,
    "Training loss averaged over logged updates in each 1k interval. K uses only blank cells in the loss.",
    fontsize=10,
    color="#45596b",
)
for col, d in enumerate(("easy", "medium", "hard")):
    top, bottom = axes[:, col]
    top.set_title(d.title(), loc="left", weight="bold")
    for (tag, name), color in zip(
        names.items(), ("#68798b", "#1469bb", "#bc4c1d"), strict=True
    ):
        with (raw / name / d / "metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        dev = [r for r in rows if r["dev/count"]]
        x = np.arange(1000, 20001, 1000)
        assert [int(r["step"]) for r in dev] == x.tolist()
        assert all(int(r["dev/count"]) == 64 for r in dev)
        loss = [
            np.mean(
                [float(r["train/loss"]) for r in rows if t - 1000 < int(r["step"]) <= t]
            )
            for t in x
        ]
        top.semilogy(x, loss, color=color, label=tag, lw=2)
        bottom.plot(
            x,
            [float(r["dev/exact_match"]) for r in dev],
            color=color,
            marker=".",
            lw=1.7,
        )
    bottom.set_ylim(-0.03, 1.04)
    bottom.yaxis.set_major_formatter(PercentFormatter(1))
    bottom.set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5k", "10k", "15k", "20k"])
    for ax in (top, bottom):
        ax.grid(axis="y", color="#d7dfe4", alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("Training loss (log)")
axes[1, 0].set_ylabel("EMA exact match / 64 dev")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    ncol=3,
    loc="upper right",
    bbox_to_anchor=(0.98, 0.99),
    frameon=False,
)
fig.text(0.52, 0.055, "Optimizer updates", ha="center")
fig.savefig(here / "curves.png", dpi=165)
