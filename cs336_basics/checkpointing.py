import os
import random
from typing import BinaryIO, IO

import numpy as np
import torch

type CheckpointPath = str | os.PathLike | BinaryIO | IO[bytes]


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: CheckpointPath,
    *,
    elapsed_time: float = 0.0,
    ablation: str | None = None,
) -> None:
    # Store NumPy's keys as plain integers for torch.load(weights_only=True).
    name, keys, pos, has_gauss, cached = np.random.get_state()
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "elapsed_time": elapsed_time,
        "numpy_rng": (name, keys.tolist(), pos, has_gauss, cached),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
    }
    if ablation is not None:
        checkpoint["ablation"] = ablation
    if torch.cuda.is_initialized():
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()

    torch.save(checkpoint, out)


def load_training_checkpoint(
    src: CheckpointPath,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    ablation: str | None = None,
) -> tuple[int, float]:
    checkpoint = torch.load(src, map_location="cpu", weights_only=True)
    # NoPE and post-norm have the same state_dict keys and shapes as the baseline.
    saved = checkpoint.get("ablation", "baseline")
    if saved != (ablation or "baseline"):
        raise ValueError(f"Checkpoint requires scripts.train_ablation --ablation {saved}")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    # Older checkpoints contain only the model, optimizer and iteration.
    if "numpy_rng" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng"])
    if "python_rng" in checkpoint:
        random.setstate(checkpoint["python_rng"])
    if "torch_rng" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng"])
    if "cuda_rng" in checkpoint and torch.cuda.is_available():
        for index, state in enumerate(checkpoint["cuda_rng"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(state, index)

    return checkpoint["iteration"], checkpoint.get("elapsed_time", 0.0)


def load_checkpoint(
    src: CheckpointPath,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """Keep the assignment's iteration-only return value."""
    iteration, _ = load_training_checkpoint(src, model, optimizer)
    return iteration
