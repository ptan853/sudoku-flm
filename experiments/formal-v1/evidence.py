"""Bundle audit inputs, excluding credentials, cloud details, raw training data and weights."""

import zipfile
from audit import sha, store, names, raw, here, Path

files = []
for d in ("easy", "medium", "hard"):
    files += [here / f"{d}.manifest.json"]
    for tag, name in names.items():
        root = raw / name / d
        files.extend(
            root / p
            for p in (
                "metrics.csv",
                "config.yaml",
                "cost.json",
                "run.json",
                "validation/predictions.json",
                "validation/result.json",
            )
        )
        if tag != "FLM":
            key = f"{tag}-{d}"
            files.extend(store / key / f"{key}.{ext}" for ext in ("sha256", "tar.gz"))
for t in "RK":
    files.append(Path(f"outputs/count-v1/export/{t}.sha256"))
    files.append(store / f"confidence/{t}.json")
for name in (
    "results.csv",
    "paired.csv",
    "copy.csv",
    "errors.csv",
    "weights.csv",
    "curves.png",
    "report.md",
    "examples.md",
):
    files.append(here / name)
paths = [p.resolve().relative_to(Path.cwd()) for p in files]
assert len(set(paths)) == len(paths)
evidence = store / "evidence.zip"
with zipfile.ZipFile(evidence, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p)
    z.writestr(
        "outputs/formal-v1/evidence.sha256", "".join(f"{sha(p)}  {p}\n" for p in paths)
    )
with zipfile.ZipFile(evidence) as z:
    assert z.testzip() is None
print(evidence, len(paths), sha(evidence))
