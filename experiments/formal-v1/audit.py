"""Recompute the three-way validation comparison from every saved prediction."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import tomllib

import numpy as np

here = Path(__file__).resolve().parent
rules = tomllib.loads(Path("configs/benchmark.toml").read_text())
names = {"FLM": "repro-v1", "R": "rope-v1", "K": "rope-blank"}
raw = Path("outputs/benchmark")
store = Path("outputs/formal-v1")
hard_hash = {
    "R": "bf086660303cdcd609f8ea03808b47af910048f9d8a2c5df09fa53bd99abeac2",
    "K": "da52729f5d7cc73138cb28e48a96820efa405af52663af3dd84e499995292f40",
}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(tag, d):
    folder = raw / names[tag] / d
    run = read(folder / "run.json")
    cost = read(folder / "cost.json")
    val = folder / "validation"
    result = read(val / "result.json")
    manifest = read(here / f"{d}.manifest.json")
    assert (
        run["data"] == manifest
        and run["baseline"] == rules["baseline"]
        and run["protocol"] == rules["protocol"]
    )
    assert run["options"]["micro_batch"] == 256 and run["options"]["run"] == names[tag]
    assert manifest["config"] == dict(
        seed=42, dev_seed=1000000, train=48000, dev=1000, validation=2000
    )
    data = Path("data/benchmark") / d
    for split, rec in manifest["splits"].items():
        assert sha(data / f"{split}.jsonl") == rec["sha256"]
    assert result["data"] == manifest["splits"]["validation"]["sha256"]
    expected = dict(
        parameters=28559116,
        seed=1,
        batch=64,
        steps=180,
        updates=20000,
        count=2000,
        split="validation",
        difficulty=d,
    )
    assert all(result[k] == v for k, v in expected.items())
    assert cost["step"] == 20000 and cost["status"] == "completed"
    if tag != "FLM":
        key = f"{tag}-{d}"
        package = store / key
        checks = {
            line.split()[1]: line.split()[0]
            for line in (package / f"{key}.sha256").read_text().splitlines()
        }
        assert sha(package / f"{key}.tar.gz") == checks[f"{key}.tar.gz"]
        if d == "hard":
            assert result["checkpoint"] == hard_hash[tag]
    with (folder / "metrics.csv").open() as f:
        logs = list(csv.DictReader(f))
    assert [int(row["step"]) for row in logs] == [1, *range(10, 20001, 10)]
    pred = read(val / "predictions.json")
    assert len(pred) == 2000
    correct = []
    changed = 0
    with (data / "validation.jsonl").open() as f:
        for i, (r, line) in enumerate(zip(pred, f, strict=True)):
            ids = json.loads(line)["input_ids"]
            tokens = r["prediction"]
            assert r["index"] == i and len(tokens) == 89
            ok = tokens == ids[91:]
            assert r["correct"] == ok
            changed += any(x and x != y for x, y in zip(ids[1:90], tokens, strict=True))
            correct.append(ok)
    if tag == "K":
        assert changed == 0
    count = sum(correct)
    pct = 100 * count / 2000
    assert count == result["correct"] and pct == result["accuracy_percent"]
    train = cost["system/gpu_hours"]
    ev = result["eval_gpu_hours"]
    paper = rules["paper_percent"][d]
    return np.array(correct), dict(
        difficulty=d,
        model=tag,
        correct=count,
        **{k: result[k] for k in ("count", "parameters", "updates", "steps", "gpu")},
        accuracy=pct,
        paper=paper,
        delta_paper_pp=round(pct - paper, 2),
        train_hours=round(train, 6),
        eval_hours=round(ev, 6),
        gpu_hours=round(train + ev, 6),
        estimated_cny=round((train + ev) * cost["hourly_cny"], 4),
        sampling_seconds=round(result["sampling_seconds"], 3),
        peak_gib=round(max(float(r["system/peak_allocated_gib"]) for r in logs), 3),
        changed_given_or_separator=changed,
        checkpoint_sha256=result["checkpoint"],
    )


def compare(d, a, b, hits):
    x = hits[a].astype(int) - hits[b].astype(int)
    rng = np.random.default_rng(42)
    draws = rng.multinomial(
        len(x), [(x == -1).mean(), (x == 0).mean(), (x == 1).mean()], size=10000
    )
    lo, hi = np.percentile((draws[:, 2] - draws[:, 0]) * 100 / len(x), [2.5, 97.5])
    return dict(
        difficulty=d,
        model=a,
        reference=b,
        gained=int((x == 1).sum()),
        lost=int((x == -1).sum()),
        delta_pp=round(x.mean() * 100, 2),
        low=round(lo, 2),
        high=round(hi, 2),
    )


def save(name, rows):
    with (here / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    results, paired, copies = [], [], []
    for d in sys.argv[1:] or ("easy", "medium", "hard"):
        hits = {}
        for tag in names:
            hits[tag], record = audit(tag, d)
            results.append(record)
            print(d, tag, record["correct"], record["accuracy"])
        r = read(raw / names["R"] / d / "validation/predictions.json")
        changed, rescued, gained_clean = 0, 0, 0
        with (Path("data/benchmark") / d / "validation.jsonl").open() as source:
            for i, (record, line) in enumerate(zip(r, source, strict=True)):
                ids = json.loads(line)["input_ids"]
                original = record["prediction"]
                patched = [q or x for q, x in zip(ids[1:90], original, strict=True)]
                changed += patched != original
                rescued += int(not hits["R"][i] and patched == ids[91:])
                gained_clean += int(
                    hits["K"][i] and not hits["R"][i] and patched == original
                )
        copies.append(
            dict(
                difficulty=d,
                changed=changed,
                rescued=rescued,
                gains_with_intact_givens=gained_clean,
            )
        )
        for a, b in (("R", "FLM"), ("K", "FLM"), ("K", "R")):
            paired.append(compare(d, a, b, hits))
            print(paired[-1])
    if len(sys.argv) == 1:
        save("results.csv", results)
        save("paired.csv", paired)
        save("copy.csv", copies)
