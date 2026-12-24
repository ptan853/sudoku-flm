"""Plot actual logged values. No interpolation between runs or smoothing."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

here = Path(__file__).resolve().parent
fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True, sharey="row")
fig.subplots_adjust(
    left=0.075, right=0.98, bottom=0.11, top=0.83, wspace=0.12, hspace=0.17
)
fig.text(
    0.075,
    0.935,
    "Gaussian FLM   /   Sudoku",
    fontsize=19,
    weight="bold",
    color="#152843",
)
fig.text(
    0.075,
    0.89,
    "Baseline reproduction  •  20,000 updates per model  •  EMA development metrics on 64 fixed puzzles",
    fontsize=10,
    color="#486175",
)
for col, d in enumerate(("easy", "medium", "hard")):
    with (
        here.parents[1] / "outputs/benchmark/repro-v1" / d / "metrics.csv"
    ).open() as file:
        rows = list(csv.DictReader(file))
    dev = [r for r in rows if r["dev/count"]]
    assert len(dev) == 20 and all(r["dev/count"] == "64" for r in dev)
    x = [int(r["step"]) for r in dev]
    a, b = axes[:, col]
    a.set_title(d.title(), fontsize=12, weight="bold", loc="left")
    a.semilogy(
        [int(r["step"]) for r in rows],
        [float(r["train/loss"]) for r in rows],
        lw=0.8,
        c="#4786c3",
        alpha=0.8,
        label="Train",
    )
    a.semilogy(
        x,
        [float(r["dev/loss"]) for r in dev],
        "o-",
        c="#cf571b",
        ms=3.5,
        lw=1.5,
        label="Dev (EMA)",
    )
    b.plot(x, [float(r["dev/exact_match"]) for r in dev], "o-", ms=4, c="#087b6e", lw=2)
    b.set_ylim(-0.03, 1.03)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5k", "10k", "15k", "20k"])
    for ax in (a, b):
        ax.grid(axis="y", color="#dde5ec")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#435a71")
    a.legend(frameon=False, fontsize=9)
axes[0, 0].set_ylabel("Token loss · log scale")
axes[1, 0].set_ylabel("Dev exact match")
fig.supxlabel("Optimizer updates", fontsize=10, y=0.03)
fig.savefig(here / "curves.png", dpi=150)
