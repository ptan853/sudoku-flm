"""Load the exact upstream generator without modifying its sampling logic."""

import hashlib
import importlib.util
import sys
from pathlib import Path

REVISION = "30def79976ca3b1cdcb5fcbfa0165524e44001de"
UPSTREAM = Path("third_party/s-flm")
DIGEST = "c6a842526132ec96bf3098bec66d6e54780dad16cb7fb73481a81b88e97e6779"


def generator(root=UPSTREAM):
    path = root / "sudoku_generator.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run git submodule update --init --recursive from the project root."
        )
    # Windows Git can check out the pinned source with CRLF line endings.
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected upstream source at {path}")
    spec = importlib.util.spec_from_file_location("sudoku_generator", path)
    module = importlib.util.module_from_spec(spec)
    # Pool workers on Linux resolve _generate_one by module name.
    sys.modules[spec.name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.generate_sudoku_dataset
