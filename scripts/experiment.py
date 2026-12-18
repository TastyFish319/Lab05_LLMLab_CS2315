import argparse
import csv
import json
import math
import shutil
from datetime import datetime, UTC
from pathlib import Path

import torch


FIELDS = [
    "step", "tokens", "elapsed_time", "lr", "train_loss", "val_loss",
    "val_perplexity", "tokens_per_second", "peak_gpu_mib"
]


def resume_config(checkpoint: str | None) -> dict:
    if not checkpoint:
        return {}

    path = Path(checkpoint).resolve()
    config_path = path.with_name("config.json")
    if path.name != "checkpoint.pt" or not config_path.is_file():
        return {}

    config = json.loads(config_path.read_text(encoding="utf-8"))
    return config.get("args", {})


def create_run_dir(root: Path, name: str) -> Path:
    # Reserve the directory atomically, even when several jobs start together.
    if not name.strip() or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("--run-name must be a single nonempty directory name")

    root.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        path = root / (name if index == 1 else f"{name}-{index:02d}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def prepare_run(
    args: argparse.Namespace,
    start_step: int,
    num_params: int,
    train_size: int,
    val_size: int
) -> Path:
    # 1. Keep each invocation independent, including resumed runs.
    source = resume_config(args.resume_from)
    if source:
        for key in (
            "vocab_size", "context_length", "d_model", "d_ff", "num_layers",
            "num_heads", "rope_theta", "batch_size", "beta1", "beta2", "eps",
            "weight_decay"
        ):
            if source[key] != getattr(args, key):
                raise ValueError(f"Cannot change {key} when resuming this checkpoint")

    run_dir = create_run_dir(Path(args.experiments_dir), args.run_name)
    config = {
        "args": vars(args),
        "created_at": datetime.now(UTC).isoformat(),
        "start_step": start_step,
        "num_params": num_params,
        "train_tokens": train_size,
        "val_tokens": val_size,
        "target_tokens": args.batch_size * args.context_length * args.max_steps,
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(args.device) if torch.device(args.device).type == "cuda" else None
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )

    # 2. Copy only the history preceding the next update.
    with open(run_dir / "training.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        if source:
            history = Path(args.resume_from).resolve().with_name("training.csv")
            if history.is_file():
                with open(history, newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        if int(row["step"]) > start_step:
                            break
                        writer.writerow({key: row.get(key) for key in FIELDS})

    return run_dir


def export_file(source: Path, destination: str | None) -> None:
    # Optional copies for callers using the original CLI output paths.
    if destination and source.resolve() != Path(destination).resolve():
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


class BestWeights:
    """Track the lowest finite validation loss independently of periodic checkpoints."""

    def __init__(self, run_dir: Path, resume_from: str | None, start_step: int):
        self.path = run_dir / "best.pt"
        self.loss = math.inf
        if not resume_from or Path(resume_from).name != "checkpoint.pt":
            return

        # Only inherit weights from the history included in this run.
        source = Path(resume_from).resolve().with_name("best.pt")
        if not source.is_file():
            return
        best = torch.load(source, map_location="cpu", weights_only=True)
        if best["iteration"] <= start_step and math.isfinite(best["val_loss"]):
            shutil.copyfile(source, self.path)
            self.loss = best["val_loss"]
            print(f"Inherited best validation loss {self.loss:.6f} at step {best['iteration']}")

    def update(self, model: torch.nn.Module, iteration: int, val_loss: float) -> None:
        if not math.isfinite(val_loss) or val_loss >= self.loss:
            return

        # Keep the previous best intact if writing the new weights is interrupted.
        pending = self.path.with_suffix(".tmp")
        torch.save({
            "model": model.state_dict(),
            "iteration": iteration,
            "val_loss": val_loss
        }, pending)
        pending.replace(self.path)
        self.loss = val_loss
        print(f"Saved best.pt at step {iteration} | Val loss: {val_loss:.6f}", flush=True)
