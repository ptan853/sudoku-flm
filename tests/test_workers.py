from sudoku_flm import dataset


def test_prepare_passes_workers(tmp_path, monkeypatch):
    actual = dataset.generate
    observed = []

    def spy(cfg, difficulty, workers=1):
        observed.append(workers)
        return actual(cfg, difficulty)

    monkeypatch.setattr(dataset, "generate", spy)
    dataset.prepare(tmp_path / "easy", dataset.settings("smoke"), "easy", workers=12)
    assert observed == [12]
