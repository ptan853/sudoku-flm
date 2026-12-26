import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("solve", Path("solve.py"))
solve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solve)


def test_encode_only_clues():
    puzzle = json.loads(Path("experiments/time-strat/order-example.json").read_text())[
        "puzzle"
    ]
    text = "".join(map(str, puzzle))
    ids = solve.encode(text.replace("0", "."))
    assert len(ids) == 91 and ids[0] == ids[-1] == 11
    assert ids[10:90:10] == [10] * 8
    assert [i for i in ids[1:-1] if i != 10] == puzzle


@pytest.mark.parametrize(
    "text",
    [
        "",
        "0" * 80 + "x",
        "11" + "0" * 79,
        "1" + "0" * 8 + "1" + "0" * 71,
        "1" + "0" * 9 + "1" + "0" * 70,
    ],
)
def test_bad_input(text):
    with pytest.raises(ValueError):
        solve.encode(text)


def test_download_cache_and_local(tmp_path, monkeypatch):
    data = b"fixture"
    monkeypatch.setitem(solve.HASHES, "hard", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(solve, "urlopen", lambda url, timeout: BytesIO(data))
    path = solve.weights("hard", None, tmp_path)
    monkeypatch.setattr(
        solve, "urlopen", lambda *a, **kw: pytest.fail("unexpected network")
    )
    assert solve.weights("hard", None, tmp_path) == path
    assert solve.weights("hard", path, tmp_path) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        solve.weights("hard", None, tmp_path)


def test_incomplete_download(tmp_path, monkeypatch):
    monkeypatch.setattr(solve, "urlopen", lambda url, timeout: BytesIO(b"partial"))
    with pytest.raises(ValueError, match="SHA-256"):
        solve.weights("easy", None, tmp_path)
    assert not list(tmp_path.iterdir())
