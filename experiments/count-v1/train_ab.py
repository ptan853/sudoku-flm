"""Reuse the frozen training loop and the original FLM CE computation."""

from pathlib import Path
import sys
from unittest.mock import patch

from sudoku_flm import train
from sudoku_flm.count import count_loss


class CountFLM(train.SudokuFLM):
    def forward(self, **kwargs):
        output = super().forward(**kwargs)
        if self._capture is not None:
            self._capture.append(output)
        return output

    _capture = None

    def training_step(self, batch, batch_idx):
        self._capture = []
        try:
            ce = super().training_step(batch, batch_idx)
            (log_p,) = self._capture
        finally:
            self._capture = None
        count = count_loss(log_p[:, 91:].float().exp(), batch[:, 1:90], self.mode)
        if self.global_step % 100 == 0:
            self.ce_count = (ce.detach(), count.detach())
        return ce + self.weight * count


class CountMonitor(train.Monitor):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (trainer.global_step - 1) % 100 == 0:
            ce, count = pl_module.ce_count
            self.writer.add_scalar("train/ce", ce.item(), trainer.global_step)
            self.writer.add_scalar("train/count", count.item(), trainer.global_step)
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    assert mode in ("A", "B")
    weight = Path("outputs/count-v1/weight.txt").read_text().strip()
    CountFLM.mode, CountFLM.weight = mode, float(weight)
    assert 0 < CountFLM.weight < 10
    sys.argv.extend(
        [
            "--profile",
            "benchmark",
            "--difficulty",
            "hard",
            "--micro-batch",
            "256",
            "--run",
            f"count-v1-{mode}-{weight}",
            "--hourly-cny",
            "2.68",
        ]
    )
    with (
        patch.object(train, "SudokuFLM", CountFLM),
        patch.object(train, "Monitor", CountMonitor),
    ):
        train.main()
