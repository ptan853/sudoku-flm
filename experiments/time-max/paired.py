"""Compare the two frozen Hard runs on exactly the same 2,000 items."""

from pathlib import Path
import csv
import json
import hashlib
from sudoku_flm.error_types import summarize

data = Path("data/benchmark/hard/validation.jsonl").read_bytes()
ids = [json.loads(line)["input_ids"] for line in data.splitlines()]
rows = []
hits = []
for run in ("time-strat", "time-max"):
    root = Path("outputs/benchmark") / run / "hard/validation"
    rec = json.loads((root / "result.json").read_text())
    if run == "time-max":
        assert (
            rec["checkpoint"]
            == json.loads(Path("outputs/time-max/result.json").read_text())[
                "checkpoint"
            ]
        )
    assert rec["data"] == hashlib.sha256(data).hexdigest()
    assert (rec["updates"], rec["steps"], rec["seed"], rec["batch"], rec["count"]) == (
        20000,
        180,
        1,
        64,
        2000,
    )
    preds = json.loads((root / "predictions.json").read_text())
    assert [p["index"] for p in preds] == list(range(2000))
    answers = [p["prediction"] for p in preds]
    ok = [v[91:] == p for v, p in zip(ids, answers, strict=True)]
    assert sum(ok) == rec["correct"]
    hits.append(ok)
    rows.append(
        dict(
            run=run,
            **summarize(ids, answers),
            checkpoint=rec["checkpoint"],
            seconds=rec["sampling_seconds"],
        )
    )
for i, r in enumerate(rows):
    r["unique_correct"] = sum(a and not b for a, b in zip(hits[i], hits[1 - i]))
    print(r["run"], r["correct"], r["unique_correct"], r["wrong_blank_cells"])
with Path(__file__).with_name("paired.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
