"""Offline diagnostics on saved dev predictions. Never used during generation."""

import csv
import json
from pathlib import Path

import numpy as np

here = Path(__file__).parent
cells = np.flatnonzero(np.arange(89) % 10 != 9)
idx = np.arange(81).reshape(9, 9)
groups = np.concatenate(
    (idx, idx.T, idx.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9))
)
peer = np.zeros((81, 81), bool)
for g in groups:
    peer[np.ix_(g, g)] = True
np.fill_diagonal(peer, False)
neighbors = np.where(peer)[1].reshape(81, 20)
digits = np.arange(1, 10)


def rounds(q, truth):
    """Round of first determination by simultaneous naked and hidden singles."""
    board = q.copy()
    depth = np.where(q == 0, -1, 0)
    for step in range(1, 82):
        present = np.eye(10, dtype=bool)[board][:, :, 1:]
        counts = present.transpose(0, 2, 1).astype("f") @ peer.astype("f")
        possible = (counts.transpose(0, 2, 1) == 0) & (board[:, :, None] == 0)
        forced = possible & (possible.sum(2, keepdims=True) == 1)
        for part in np.split(groups, 3):
            p = possible[:, part, :]
            forced[:, part, :] |= p & (p.sum(2, keepdims=True) == 1)
        targets = forced.any(2)
        if not targets.any():
            break
        assert (forced.sum(2) <= 1).all()
        board[targets] = forced.argmax(2)[targets] + 1
        assert (board[targets] == truth[targets]).all()
        depth[targets] = step
    return depth


def analyze(d, tag, n):
    ids = np.array(
        [
            json.loads(x)["input_ids"]
            for x in Path(f"data/benchmark/{d}/dev.jsonl").read_text().splitlines()
        ]
    )
    q, truth = ids[:, 1 + cells], ids[:, 91 + cells]
    depth = rounds(q, truth)
    predictions = []
    for s in range(1, n + 1):
        path = (
            Path(f"outputs/noise-v1/{d}/{s:02}.npz")
            if tag == "base"
            else Path(f"outputs/count-v1/{tag}-{s}.npz")
        )
        with np.load(path, allow_pickle=False) as f:
            pred = f["pred"]
            assert pred.shape == (1000, 89)
            assert np.array_equal(f["correct"], (pred == ids[:, 91:]).all(1))
            predictions.append(pred)
    raw = np.stack(predictions)
    p = raw[:, :, cells]
    wrong = p != truth
    blank = q == 0
    miss = wrong & blank
    failed = (raw != ids[:, 91:]).any(2)
    sep = (raw[:, :, 9::10] != 10).any(2)
    bad = ((p < 1) | (p > 9)).any(2)
    changed = (wrong & ~blank).any(2)
    valid = (p >= 1) & (p <= 9)
    clashes = (q[:, neighbors] == p[:, :, :, None]).any(3) & blank & valid
    # Only compare originally blank squares with other originally blank squares.
    a, b = np.where(np.triu(peer, 1))
    dup = (p[:, :, a] == p[:, :, b]) & valid[:, :, a] & (blank[:, a] & blank[:, b])
    row, col, box = [
        dup[:, :, mask].any(2)
        for mask in (
            a // 9 == b // 9,
            a % 9 == b % 9,
            (a // 27 == b // 27) & (a % 9 // 3 == b % 9 // 3),
        )
    ]
    line = row | col
    anydup = box | line
    broken = changed | clashes.any(2) | bad | sep
    assert np.array_equal(failed, broken | anydup)
    cnt = wrong.sum(2)[failed]
    early = (depth > 0) & (depth <= 3)
    late = (depth >= 7) | (depth < 0)
    both = early.any(1) & late.any(1)
    error_rate = miss.mean(0)

    def within(mask):
        if not both.any():
            return None
        rates = (mask * error_rate).sum(1)[both] / mask.sum(1)[both]
        return round(100 * rates.mean(), 3)

    summary = dict(
        matched_puzzles=both.sum(),
        early_pct=within(early),
        late_pct=within(late),
        difficulty=d,
        model=tag,
        runs=n,
        failed=failed.sum(),
        bad_separator=sep.sum(),
        invalid_digit=bad.sum(),
        clue_changed=changed.sum(),
        only_clue_wrong=(failed & ~miss.any(2) & ~sep).sum(),
        blocked_by_given=clashes.any(2).sum(),
        only_blank_dups=(failed & ~broken).sum(),
        blank_dups=anydup.sum(),
        row=row.sum(),
        col=col.sum(),
        box=box.sum(),
        line_only=(line & ~box).sum(),
        box_only=(box & ~line).sum(),
        both=(box & line).sum(),
        all_three=(row & col & box).sum(),
        median_errors=float(np.median(cnt)),
        one=(cnt == 1).sum(),
        two_to_three=((cnt >= 2) & (cnt <= 3)).sum(),
        four_to_nine=((cnt >= 4) & (cnt <= 9)).sum(),
        ten_plus=(cnt >= 10).sum(),
        blank_errors=miss.sum(),
        blocked_errors=clashes.sum(),
        all_failed=failed.all(0).sum(),
        mixed=(failed.any(0) & ~failed.all(0)).sum(),
        repeated_miss=miss.all(0).sum(),
        blank_count=blank.sum(),
        first_round_solved=((depth >= 0) & (depth <= 1)).all(1).sum(),
    )
    details = []
    for label, sel in [
        ("first", depth == 1),
        ("2-3", (depth >= 2) & (depth <= 3)),
        ("4-6", (depth >= 4) & (depth <= 6)),
        ("7+", depth >= 7),
        ("unresolved", depth < 0),
    ]:
        total = n * sel.sum()
        errors = miss[:, sel].sum()
        if total:
            details.append(
                dict(
                    difficulty=d,
                    model=tag,
                    runs=n,
                    rounds=label,
                    positions=total,
                    errors=errors,
                    rate_pct=round(100 * errors / total, 3),
                )
            )
    return summary, details


if __name__ == "__main__":
    summary, details = [], []
    for d in ("easy", "medium", "hard"):
        a, b = analyze(d, "base", 20)
        summary.append(a)
        details.extend(b)
    for tag in ["base", "A", "B", "P", "M", "R", "S", "K"]:
        if tag in "SK" and not Path(f"outputs/count-v1/{tag}.json").exists():
            continue
        a, b = analyze("hard", tag, 3)
        summary.append(a)
        details.extend(b)
    for name, rows in [("boards", summary), ("cells", details)]:
        with (here / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
