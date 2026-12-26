"""Package only whitelisted audit inputs. Run from the repository root."""

import hashlib
import sys
import zipfile
from pathlib import Path

draft = "--draft" in sys.argv
paths = []
groups = []
for name in ("repro-v1", "rope-v1", "rope-blank", "time-strat", "time-max"):
    for d in ("easy", "medium", "hard"):
        p = Path("outputs/benchmark") / name / d
        if draft and not (p / "validation/result.json").is_file():
            continue
        groups.append(f"{name}/{d}")
        paths.extend(
            p / filename
            for filename in (
                "run.json",
                "cost.json",
                "config.yaml",
                "metrics.csv",
                "validation/result.json",
                "validation/predictions.json",
            )
        )
        if name in ("rope-v1", "rope-blank"):
            key = ("R" if name == "rope-v1" else "K") + "-" + d
            paths.extend(
                Path("outputs/formal-v1") / key / (key + ending)
                for ending in (".sha256", ".tar.gz")
            )
for run in ("time-max", "time-v1"):
    paths.extend(Path("outputs") / run / f for f in ("result.json", "dev.npz"))
paths.append(Path("outputs/time-strat/hard-dev.npz"))
if not draft:
    for difficulty in ("easy", "medium", "hard"):
        for level in (0, 10, 100, 500, 1000, 5000, 10000):
            paths.append(Path("outputs/rho-dev") / f"{difficulty}-{level:05d}.npz")
assert len(paths) == len(set(paths))
dest = Path("outputs") / ("audit-draft.zip" if draft else "audit.zip")
with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
    checks = []
    for p in paths:
        content = p.read_bytes()
        z.writestr(p.as_posix(), content)
        checks.append(f"{hashlib.sha256(content).hexdigest()}  {p}")
    if not draft:
        # Evaluation-only references stay inside the archive, outside training paths.
        for d in ("easy", "medium", "hard"):
            raw = (Path("data/benchmark") / d / "validation.jsonl").read_bytes()
            name = f"outputs/references/{d}.jsonl"
            z.writestr(name, raw)
            checks.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
    z.writestr("outputs/submission.sha256", "\n".join(checks) + "\n")
    z.writestr("outputs/included.txt", "\n".join(groups) + "\n")
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
print(dest, len(groups), "groups", dest.stat().st_size, "bytes")
