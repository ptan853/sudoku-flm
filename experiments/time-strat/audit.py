"""Recompute every frozen score and paired change from validation predictions."""

import csv
import hashlib
import json
import sys
import tomllib
from pathlib import Path
from sudoku_flm.error_types import summarize

here = Path(__file__).resolve().parent
rules = tomllib.loads(Path("configs/benchmark.toml").read_text())


def read(p):
    return json.loads(p.read_text())


def boards(folder):
    rows = read(folder / "predictions.json")
    assert [r["index"] for r in rows] == list(range(2000))
    return rows


def audit(d, run="time-strat"):
    root = Path("outputs/benchmark") / run / d
    data = Path(f"data/benchmark/{d}/validation.jsonl").read_bytes()
    manifest = read(here.parent / "formal-v1" / f"{d}.manifest.json")
    assert manifest == read(root / "run.json")["data"]
    v = root / "validation"
    r = read(v / "result.json")
    cost = read(root / "cost.json")
    assert cost["status"] == "completed" and cost["step"] == r["updates"] == 20000
    assert (
        hashlib.sha256(data).hexdigest()
        == r["data"]
        == manifest["splits"]["validation"]["sha256"]
    )
    assert (
        r["steps"] == 180
        and r["seed"] == 1
        and r["count"] == 2000
        and r["parameters"] == 28559116
    )
    ids = [json.loads(s)["input_ids"] for s in data.splitlines()]
    rows = boards(v)
    pred = [row["prediction"] for row in rows]
    good = [x[91:] == y for x, y in zip(ids, pred, strict=True)]
    assert good == [row["correct"] for row in rows] and sum(good) == r["correct"]
    stats = summarize(ids, pred)
    pct = stats["correct_pct"]
    assert pct == r["accuracy_percent"]
    out = dict(
        difficulty=d,
        **stats,
        paper=rules["paper_percent"][d],
        delta_paper=round(pct - rules["paper_percent"][d], 2),
    )
    for tag, name in [("FLM", "repro-v1"), ("R", "rope-v1"), ("K", "rope-blank")]:
        other = Path("outputs/benchmark") / name / d / "validation"
        assert read(other / "result.json")["data"] == r["data"]
        before = [row["correct"] for row in boards(other)]
        out[tag] = sum(before) / 20
        out[tag + "_delta_pp"] = round(pct - out[tag], 2)
        out[tag + "_gains"] = sum(a and not b for a, b in zip(good, before))
        out[tag + "_losses"] = sum(b and not a for a, b in zip(good, before))
    hours = cost["system/gpu_hours"] + r["eval_gpu_hours"]
    out.update(
        parameters=r["parameters"],
        updates=r["updates"],
        gpu=r["gpu"],
        train_hours=round(cost["system/gpu_hours"], 6),
        eval_hours=round(r["eval_gpu_hours"], 6),
        gpu_hours=round(hours, 6),
        estimated_cny=round(hours * cost["hourly_cny"], 4),
        checkpoint=r["checkpoint"],
    )
    print(d, pct, out["K_delta_pp"], hours)
    return out


if __name__ == "__main__":
    uniform = "--uniform" in sys.argv
    args = [arg for arg in sys.argv[1:] if arg != "--uniform"]
    run = "time-max" if uniform else "time-strat"
    records = [audit(d, run) for d in args or ("easy", "medium", "hard")]
    if len(records) == 3:
        with (here.parent / run / "results.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
