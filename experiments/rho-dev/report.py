"""Recompute scores after all paired runs. No GPU required."""

import sys
import csv
import numpy as np
from run import archive, dev, digest, hashes, here, levels, out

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
                row[name + "_before180"] = int((m & (f < 180)).sum())
                row[name + "_wrong_before180"] = int((m & wrong & (f < 180)).sum())
            yield row


if __name__ == "__main__":
    rows = [row for d in hashes for row in summarize(d)]
    with (out / "summary.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["difficulty"], r["rho"], r["em_pct"], r["delta_pp"])
