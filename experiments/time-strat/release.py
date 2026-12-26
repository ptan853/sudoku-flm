"""Create a standalone submission from the clean Git tree and verified audit pack."""

import hashlib
from pathlib import Path
import subprocess
import zipfile


def git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args])


def tracked(folder):
    if git(folder, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"Commit tracked changes first in {folder}")
    return [
        folder / name.decode()
        for name in git(folder, "ls-files", "-z").split(b"\0")
        if name
    ]


upstream = Path("third_party/s-flm")
assert (
    git(upstream, "rev-parse", "HEAD").strip()
    == git(".", "rev-parse", f"HEAD:{upstream}").strip()
)
files = [p for p in tracked(Path(".")) if p != upstream] + tracked(upstream)
output = Path("outputs/submission")
output.mkdir(parents=True, exist_ok=True)
dest = output / "sudoku-flm-task2.zip"
checks = []
with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files + [Path("outputs/audit.zip")]:
        name = "audit.zip" if p == Path("outputs/audit.zip") else p.as_posix()
        assert p.is_file() and not p.is_symlink()
        assert Path(name).parts[0] not in {
            "expenses",
            "data",
            "outputs",
            "checkpoints",
            ".git",
        }
        assert p.suffix not in {".pem", ".ckpt", ".safetensors"}
        assert p.name not in {".env", "interview.md"}
        content = p.read_bytes()
        z.writestr(name, content)
        checks.append(f"{hashlib.sha256(content).hexdigest()}  {name}")
    z.writestr("SHA256SUMS", "\n".join(checks) + "\n")
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())
