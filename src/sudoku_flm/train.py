"""Single-GPU Lightning entry point. Run at the project root on the CUDA host."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import tomllib
from unittest.mock import patch

import hydra
import lightning as L
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, IterableDataset
from torch.utils.tensorboard import SummaryWriter

from .board import Layout, MASK
from .dataset import DIFFICULTIES, settings
from .monitor import record, score, write_json
from .upstream import REVISION, UPSTREAM

sys.path.insert(0, str(UPSTREAM.resolve()))
import algo  # noqa: E402
import dataloader  # noqa: E402
import metrics  # noqa: E402


def load_data(profile, difficulty):
    root = Path("data") / profile / difficulty
    manifest = json.loads((root / "manifest.json").read_text())
    cfg = settings(profile)
    if (manifest["revision"], manifest["difficulty"], manifest["config"]) != (
        REVISION,
        difficulty,
        cfg,
    ):
        raise ValueError("Mismatched data manifest")
    tensors = {}
    for split in ("train", "dev"):
        raw = (root / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Modified {split} data")
        ids = torch.tensor([json.loads(line)["input_ids"] for line in raw.splitlines()])
        if ids.shape != (cfg[split], 180):
            raise ValueError(f"Unexpected {split} dimensions")
        tensors[split] = ids
    return tensors["train"], tensors["dev"], manifest


class Batches(IterableDataset):
    """Continuous shuffled passes, including remainders across pass boundaries."""

    def __init__(self, ids, batch, seed):
        self.ids, self.batch, self.seed = ids, batch, seed
        self.offset = 0

    def __iter__(self):
        epoch, pos = divmod(self.offset, len(self.ids))
        pending = torch.empty(0, dtype=torch.long)
        while True:
            order = torch.randperm(
                len(self.ids),
                generator=torch.Generator().manual_seed(self.seed + epoch),
            )
            indices = torch.cat((pending, order[pos:]))
            full = len(indices) // self.batch * self.batch
            for chunk in indices[:full].split(self.batch):
                if chunk.numel():
                    yield self.ids[chunk]
            pending = indices[full:]
            epoch += 1
            pos = 0


class SudokuFLM(algo.FLM):
    """Keep upstream math and optimizer. Replace its cached data and loop bookkeeping."""

    validation_step = None  # The callback owns EMA development evaluation.

    def __init__(self, cfg, batches):
        tokenizer = dataloader.SudokuTokenizer()
        tokenizer.pad_token = "<unused>"
        # Upstream initializes a GPT-2 tokenizer solely for generic text perplexity.
        with patch.object(
            metrics.transformers.AutoTokenizer,
            "from_pretrained",
            return_value=tokenizer,
        ):
            super().__init__(cfg, tokenizer)
        self.hparams.pop("batches", None)
        self.batches = batches
        self.register_buffer("answer_mask", torch.tensor(MASK), persistent=False)
        self.pending_rng = None

    def on_train_start(self):
        self.ema.move_shadow_params_to_device(self.device)
        if self.pending_rng is not None:
            torch.cuda.set_rng_state(self.pending_rng.cpu())
            self.pending_rng = None

    def on_save_checkpoint(self, checkpoint):
        checkpoint["ema"] = self.ema.state_dict()
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state()

    def on_load_checkpoint(self, checkpoint):
        self.ema.load_state_dict(checkpoint["ema"])
        self.batches.offset = (
            checkpoint["global_step"] * self.config.loader.global_batch_size
        )
        self.pending_rng = checkpoint["cuda_rng"]

    def on_train_epoch_end(self):
        # Infinite stream; metrics are recorded per optimizer update.
        pass

    def loss_for(self, ids, accum=None):
        return self._loss(
            ids,
            self.answer_mask.expand_as(ids),
            current_accumulation_step=accum,
            train_mode=accum is not None,
        ).loss

    def training_step(self, batch, batch_idx):
        return self.loss_for(batch, batch_idx % self.trainer.accumulate_grad_batches)


def preview(writer, folder, step, row, paths):
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    from matplotlib.font_manager import findfont

    font = ImageFont.truetype(findfont("DejaVu Sans"), 17)
    panels = [("Puzzle", row[1:90]), *paths, ("Answer", row[91:])]
    image = Image.new("RGB", (232 * len(panels), 258), "white")
    draw = ImageDraw.Draw(image)
    for k, (title, tokens) in enumerate(panels):
        x = k * 232 + 8
        draw.text((x, 4), title, fill="#192c45", font=font)
        for j in range(10):
            w = 2 if j % 3 == 0 else 1
            color = "#506278" if w == 2 else "#cad4df"
            draw.line((x + j * 24, 32, x + j * 24, 248), fill=color, width=w)
            draw.line((x, 32 + j * 24, x + 216, 32 + j * 24), fill=color, width=w)
        for i, t in enumerate(tokens):
            if i % 10 == 9 or (k == 0 and not t):
                continue
            color = (
                "#b93636"
                if t != row[91 + i]
                else ("#1956a4" if row[1 + i] else "#097552")
            )
            draw.text(
                (x + i % 10 * 24 + 12, 44 + i // 10 * 24),
                str(t) if 1 <= t <= 9 else "?",
                anchor="mm",
                fill=color,
                font=font,
            )
    image.save(folder / f"step-{step:06}.png")
    writer.add_image("dev/trajectory", np.asarray(image), step, dataformats="HWC")


@torch.no_grad()
def evaluate(model, dev, writer, folder, step):
    ids = dev.to(model.device)
    n = Layout.prompt_len
    model._eval_mode()
    try:
        with torch.random.fork_rng(devices=[model.device.index]):
            torch.cuda.manual_seed(42)
            loss = model.loss_for(ids).item()
            sampler = model.sampler
            state = sampler.init_state(
                model,
                len(ids),
                num_steps=model.config.sampler.steps,
                prefix_tokens=ids[:, :n],
                prefix_lengths=torch.full((len(ids),), n, device=ids.device),
            )
            paths = []
            while not state.done:
                state = sampler.step(model, state)
                if state.step_idx in (30, 60, 120) and not state.done:
                    paths.append(
                        (f"State {state.step_idx}", state.xt[0, n:].argmax(-1).tolist())
                    )
            pred = state.xt[:, n:].tolist()
            if state.nfe != model.config.sampler.steps or not math.isfinite(loss):
                raise RuntimeError("Invalid dev evaluation")
            paths.append((f"Final {state.nfe}", pred[0]))
            preview(writer, folder, step, dev[0].tolist(), paths)
            write_json(
                folder / f"step-{step:06}.json", {"nfe": state.nfe, "predictions": pred}
            )
            return {"dev/loss": loss, **score(dev.tolist(), pred)}
    finally:
        model._train_mode()
        model.ema.collected_params.clear()


class Monitor(L.Callback):
    def __init__(self, root, args, dev, writer, started):
        self.root, self.args, self.dev, self.writer, self.started = (
            root,
            args,
            dev,
            writer,
            started,
        )
        self.losses = []
        self.previous = 0
        if args.resume:
            self.previous = json.loads((root / "cost.json").read_text())[
                "system/gpu_hours"
            ]
        self.gpu = torch.cuda.get_device_name()
        self.last = root / "checkpoints/last.ckpt"

    def on_train_start(self, trainer, pl_module):
        self.t0 = time.monotonic()
        self.last_step = trainer.global_step

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        self.lr = optimizer.param_groups[0]["lr"]
        self.norm = torch.nn.utils.get_total_norm(
            [p.grad for p in pl_module.parameters() if p.grad is not None],
            error_if_nonfinite=True,
        )

    def usage(self):
        hours = self.previous + (time.monotonic() - self.started) / 3600
        return {
            "system/gpu_hours": hours,
            "system/estimated_cny": hours * self.args.hourly_cny,
        }

    def state_dict(self):
        return {"hours": self.usage()["system/gpu_hours"]}

    def load_state_dict(self, state_dict):
        self.previous = max(self.previous, state_dict["hours"])

    def save_cost(self, step, status):
        write_json(
            self.root / "cost.json",
            {
                "gpu": self.gpu,
                "hourly_cny": self.args.hourly_cny,
                "step": step,
                "status": status,
                **self.usage(),
            },
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.losses.append(outputs["loss"].detach())
        if (batch_idx + 1) % trainer.accumulate_grad_batches:
            return
        step = trainer.global_step
        end = step == trainer.max_steps
        evaluate_now = end or step % self.args.dev_every == 0
        save = end or step % self.args.save_every == 0
        # Lightning returns loss divided by the number of accumulation batches.
        loss = torch.stack(self.losses).sum()
        self.losses.clear()
        if step == 1 or step % self.args.log_every == 0 or evaluate_now or save:
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("Non-finite loss")
            speed = (step - self.last_step) / (time.monotonic() - self.t0)
            values = {
                "train/loss": value,
                "train/lr": self.lr,
                "train/grad_norm": self.norm.item(),
                "train/steps_per_sec": speed,
            }
            if evaluate_now:
                values.update(
                    evaluate(
                        pl_module, self.dev, self.writer, self.root / "samples", step
                    )
                )
            values.update(self.usage())
            values["system/peak_allocated_gib"] = (
                torch.cuda.max_memory_allocated() / 2**30
            )
            record(self.root, self.writer, step, values)
            self.save_cost(step, "running")
            print(
                f"step {step}/{trainer.max_steps} loss={value:.5f} speed={speed:.2f} step/s "
                f"dev_em={values.get('dev/exact_match', '-')} cost={values['system/estimated_cny']:.4f} CNY",
                flush=True,
            )
            if save:
                temp = self.last.with_suffix(".part")
                trainer.save_checkpoint(temp)
                temp.replace(self.last)
                if step % self.args.save_every == 0:
                    (self.last.parent / f"step-{step:06}.ckpt").hardlink_to(self.last)
            self.t0, self.last_step = time.monotonic(), step


def config(args, rules):
    b = rules["baseline"]
    target = rules["protocol"]["effective_batch"]
    with hydra.initialize_config_dir(
        version_base="1.3", config_dir=str((UPSTREAM / "configs").resolve())
    ):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "data=sudoku",
                f"data.difficulty={args.difficulty}",
                f"model={b['model']}",
                f"algo={b['algorithm']}",
                f"sampler={b['sampler']}",
                f"sampler.steps={rules['protocol']['sampling_steps']}",
                "trainer.devices=1",
                f"loader.global_batch_size={target}",
                f"loader.batch_size={args.micro_batch}",
                f"loader.eval_batch_size={args.dev_size}",
                "loader.num_workers=0",
                f"trainer.accumulate_grad_batches={target // args.micro_batch}",
                "eval.generate_samples=false",
                "wandb=null",
            ],
        )
    cfg.seed = b["seed"]
    cfg.training.ema = b["ema"]
    cfg.optim.lr = b["learning_rate"]
    cfg.lr_scheduler.num_warmup_steps = b["warmup_steps"]
    cfg.trainer.max_steps = args.steps
    cfg.trainer.log_every_n_steps = args.log_every
    cfg.trainer.precision = "bf16-mixed"
    return cfg


def main():
    started = time.monotonic()
    rules = tomllib.loads(Path("configs/benchmark.toml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "benchmark"], default="smoke")
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="easy")
    parser.add_argument("--run", default="baseline")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--micro-batch", type=int, default=256)
    parser.add_argument("--dev-size", type=int, default=64)
    parser.add_argument("--dev-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--hourly-cny", type=float, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    total = rules["protocol"]["updates_per_model"]
    if args.steps is None:
        args.steps = total if args.profile == "benchmark" else 2
    if (
        min(
            args.steps,
            args.micro_batch,
            args.dev_size,
            args.dev_every,
            args.save_every,
            args.log_every,
        )
        <= 0
        or rules["protocol"]["effective_batch"] % args.micro_batch
        or args.steps > total
        or not math.isfinite(args.hourly_cny)
        or args.hourly_cny < 0
        or not args.run
        or Path(args.run).name != args.run
        or args.run == ".."
    ):
        parser.error("Invalid run, rate, interval, step count or microbatch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Requires a BF16-capable CUDA device")
    train, dev, manifest = load_data(args.profile, args.difficulty)
    args.dev_size = min(args.dev_size, len(dev))
    root = Path("outputs") / args.profile / args.run / args.difficulty
    cfg = config(args, rules)
    signature = {
        "data": manifest,
        "options": {
            k: v for k, v in vars(args).items() if k not in ("resume", "steps")
        },
        "baseline": rules["baseline"],
        "protocol": rules["protocol"],
    }
    if args.resume:
        if json.loads((root / "run.json").read_text()) != signature:
            parser.error("Resume configuration differs from saved run")
        checkpoint = root / "checkpoints/last.ckpt"
        if not checkpoint.exists():
            parser.error("No checkpoint")
        # Read only our own Lightning run, never a user-supplied pickle.
        saved_step = torch.load(
            checkpoint, map_location="cpu", weights_only=False, mmap=True
        )["global_step"]
        if args.steps <= saved_step:
            parser.error("--steps must exceed the saved step")
        csv_path = root / "metrics.csv"
        lines = csv_path.read_text().splitlines(keepends=True)
        kept = [
            lines[0],
            *(line for line in lines[1:] if int(line.split(",")[0]) <= saved_step),
        ]
        if len(kept) < len(lines):
            csv_path.rename(root / f"metrics-before-resume-{time.time_ns()}.csv")
            csv_path.write_text("".join(kept))
    else:
        root.mkdir(parents=True, exist_ok=False)
        for sub in ("samples", "checkpoints"):
            (root / sub).mkdir()
        write_json(root / "run.json", signature)
    OmegaConf.save(cfg, root / "config.yaml")
    L.seed_everything(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    batches = Batches(train, args.micro_batch, cfg.seed)
    model = SudokuFLM(cfg, batches)
    loader = DataLoader(batches, batch_size=None, pin_memory=True, num_workers=0)
    with SummaryWriter(
        str(root / "tensorboard"), purge_step=saved_step + 1 if args.resume else None
    ) as writer:
        monitor = Monitor(root, args, dev[: args.dev_size], writer, started)
        trainer = L.Trainer(
            accelerator="gpu",
            devices=1,
            max_steps=args.steps,
            precision=cfg.trainer.precision,
            accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
            gradient_clip_val=cfg.trainer.gradient_clip_val,
            benchmark=cfg.cudnn_benchmark,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            limit_val_batches=0,
            callbacks=[monitor],
            default_root_dir=root,
        )
        try:
            trainer.fit(
                model,
                train_dataloaders=loader,
                ckpt_path=str(monitor.last) if args.resume else None,
            )
        except BaseException:
            monitor.save_cost(trainer.global_step, "interrupted")
            raise
        monitor.save_cost(trainer.global_step, "completed")


if __name__ == "__main__":
    main()
