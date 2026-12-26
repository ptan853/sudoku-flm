import numpy as np
import sys
import json
from pathlib import Path

sys.path.insert(0, "experiments/error-v1")
from analyze import rounds, cells, peer


def get(d, split):
    x = np.array(
        [
            json.loads(line)["input_ids"]
            for line in Path(f"data/benchmark/{d}/{split}.jsonl")
            .read_text()
            .splitlines()
        ]
    )
    q, y = x[:, 1 + cells], x[:, 91 + cells]
    return x, q, y, rounds(q, y)


def ci(z):
    z = z[np.isfinite(z)]
    vals = np.random.default_rng(42).choice(z, (3000, len(z))).mean(1)
    return len(z), np.round([z.mean(), *np.quantile(vals, [0.025, 0.975])], 4)


x, q, y, r = get("hard", "dev")
z = np.load("outputs/time-max/dev.npz")
f = z["max_finish"].astype(int)
hit = z["max_pred"][:, cells] == y
assert hit.all(1).sum() == 836
c = ((np.eye(10)[q][:, :, 1:].transpose(0, 2, 1) @ peer) == 0).sum(1)
for low, high in [(0, 0), (1, 3), (4, 6), (7, 81), (-1, -1)]:
    b = (r >= low) & (r <= high)
    if b.any():
        print(
            "round",
            low,
            high,
            b.sum(),
            f[b].mean(),
            np.median(f[b]),
            (f[b] == 1).mean(),
            hit[b].mean(),
        )
i, j = np.triu_indices(81, 1)
a = (r[:, i] > 0) & (r[:, j] > 0) & (r[:, i] != r[:, j])
for name, t in [
    ("max", f),
    ("head", np.load("outputs/time-v1/dev.npz")["head_finish"].astype(int)),
]:
    sign = np.sign((r[:, i] - r[:, j]) * (t[:, i] - t[:, j]))
    for tag, b in [
        ("all", a),
        ("same candidates", a & (c[:, i] == c[:, j])),
        ("successful", a & hit.all(1)[:, None]),
    ]:
        if name == "head" and tag != "all":
            continue
        scores = np.where(b, (sign + 1) / 2, 0).sum(1)
        print(
            name,
            tag,
            "pairs",
            b.sum(),
            "before,tie,after",
            [(sign[b] == s).mean() for s in [1, 0, -1]],
            "board score",
            ci(scores / np.where(b.sum(1), b.sum(1), np.nan)),
        )
for d in ["easy", "medium", "hard"]:
    x, q, y, r = get(d, "validation")
    print(d, "blank count", (q == 0).sum())
    ok = []
    wrong = []
    for model in ["repro-v1", "rope-blank", "time-strat", "time-max"]:
        rows = json.loads(
            Path(
                f"outputs/benchmark/{model}/{d}/validation/predictions.json"
            ).read_text()
        )
        assert [row["index"] for row in rows] == list(range(len(x)))
        p = np.array([row["prediction"] for row in rows])
        ok.append((p == x[:, 91:]).all(1))
        wrong.append((p[:, cells] != y) & (q == 0))
    for tag, m in [
        ("early", (r > 0) & (r <= 3)),
        ("mid", (r >= 4) & (r <= 6)),
        ("late", r >= 7),
        ("unresolved", r < 0),
    ]:
        print(tag, m.sum(), [int((e & m).sum()) for e in wrong])
    for tag, m in [
        ("all", np.ones(len(x), bool)),
        ("by3", r.max(1) <= 3),
        ("by6", (r.max(1) > 3) & (r.max(1) <= 6)),
        ("late", r.max(1) > 6),
        ("unresolved", r.min(1) < 0),
    ]:
        if tag not in ("all", "unresolved"):
            m = m & (r.min(1) >= 0)
        if m.any():
            print(
                tag,
                m.sum(),
                [int(k[m].sum()) for k in ok],
                ci((ok[-1].astype(int) - ok[0])[m]),
            )

# The first solved example with all logical depths known and a long trajectory.
x, q, y, r = get("hard", "dev")
n = next(
    i
    for i in range(len(f))
    if hit[i].all() and r[i].max() >= 7 and r[i].min() == 0 and f[i].max() >= 8
)
assert n == 39
example = dict(
    index=n,
    puzzle=q[n].tolist(),
    solution=y[n].tolist(),
    depth=r[n].tolist(),
    finish=f[n].tolist(),
)
Path(__file__).with_name("order-example.json").write_text(json.dumps(example) + "\n")
