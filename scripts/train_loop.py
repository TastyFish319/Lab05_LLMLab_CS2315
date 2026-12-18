import argparse
import csv
import math
import random
import time
from datetime import datetime

import numpy as np
import torch

from cs336_basics.transformer import TransformerLM
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.optimizer_module import AdamW, cosine_lr, gradient_clip
from cs336_basics.data_loading import get_batch
from cs336_basics.checkpointing import save_checkpoint, load_training_checkpoint

if __package__:
    from .experiment import BestWeights, export_file, prepare_run, resume_config
    from .plot_training import plot_training
else:
    from experiment import BestWeights, export_file, prepare_run, resume_config
    from plot_training import plot_training


def parse_args():
    parser = argparse.ArgumentParser()

    # 1. Dataset
    parser.add_argument("--train-data", type=str)
    parser.add_argument("--val-data", type=str)
    parser.add_argument("--data-dtype", type=str, default="uint16")

    # 2. Model
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    # 3. Optimizer
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    # 4. Training
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    # 5. Logging and checkpointing
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--run-name", "--experiment-name", type=str, help="Name for this experiment")
    parser.add_argument("--experiments-dir", type=str, default="experiments")
    parser.add_argument("--checkpoint-path", type=str, help="Optional extra checkpoint copy")
    parser.add_argument("--log-path", type=str, help="Optional extra CSV copy")
    parser.add_argument("--resume-from", type=str, default=None)

    # Restore the previous settings first, then apply explicit CLI overrides.
    options, _ = parser.parse_known_args()
    previous = resume_config(options.resume_from)
    if previous:
        for key in ("resume_from", "checkpoint_path", "log_path"):
            previous.pop(key, None)
        parser.set_defaults(**previous)

    args = parser.parse_args()
    if not args.train_data or not args.val_data:
        parser.error("--train-data and --val-data are required for a new run")
    if args.run_name is None:
        args.run_name = datetime.now().strftime("run-%Y%m%d-%H%M%S")
    return args


def load_dataset(
    path: str,
    dtype: str = "uint16"
) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")

    try:
        raw_dtype = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"Invalid --data-dtype: {dtype}") from exc
    if raw_dtype.kind not in "iu" or not raw_dtype.isnative:
        raise ValueError("--data-dtype must be a native integer type")
    return np.memmap(path, dtype=raw_dtype, mode="r")


def validate_args(args: argparse.Namespace) -> None:
    for name in (
        "batch_size", "context_length", "max_steps", "log_interval",
        "eval_interval", "eval_batches", "checkpoint_interval", "vocab_size",
        "d_model", "d_ff", "num_layers", "num_heads", "rope_theta", "eps",
        "max_grad_norm", "max_lr",
    ):
        value = getattr(args, name)
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")

    if not 0 <= args.warmup_steps < args.max_steps:
        raise ValueError("Expected 0 <= warmup_steps < max_steps")
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must fit in an unsigned 32-bit integer")
    if args.d_model % args.num_heads or (args.d_model // args.num_heads) % 2:
        raise ValueError("d_model must be divisible by num_heads with an even RoPE head dimension")
    if not 0 <= args.min_lr <= args.max_lr:
        raise ValueError("Expected 0 <= min_lr <= max_lr")
    if not (0 <= args.beta1 < 1 and 0 <= args.beta2 < 1):
        raise ValueError("beta1 and beta2 must be in [0, 1)")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")


def validate_dataset(name: str, data: np.ndarray, context_length: int, vocab_size: int) -> None:
    if data.ndim != 1 or data.dtype.kind not in "iu" or not data.dtype.isnative:
        raise ValueError(f"{name} must be a one-dimensional array of native integer token IDs")
    if len(data) <= context_length:
        raise ValueError(f"{name} needs at least {context_length + 1} tokens")

    # Check the entire memory map without allocating a dataset-sized mask.
    chunk_size = 1 << 20
    for start in range(0, len(data), chunk_size):
        chunk = data[start:start + chunk_size]
        if chunk.min() < 0 or chunk.max() >= vocab_size:
            raise ValueError(f"{name} contains token IDs outside [0, {vocab_size}) near offset {start}")


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    num_batches: int
) -> float:

    was_training = model.training
    sampling_state = np.random.get_state()
    try:
        model.eval()
        total_loss = 0.0
        for _ in range(num_batches):
            x, y = get_batch(dataset, batch_size, context_length, device)
            total_loss += cross_entropy(model(x), y).item()
        return total_loss / num_batches
    finally:
        np.random.set_state(sampling_state)
        model.train(was_training)


def main():
    args = parse_args()

    # 1. Initialization
    validate_args(args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device

    # 2. Load datasets

    train_data = load_dataset(args.train_data, args.data_dtype)
    val_data = load_dataset(args.val_data, args.data_dtype)

    validate_dataset("train_data", train_data, args.context_length, args.vocab_size)
    validate_dataset("val_data", val_data, args.context_length, args.vocab_size)

    # 3. Initialize model

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        theta=args.rope_theta
    ).to(device)

    # 4. Initialize optimizer

    optimizer = AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay
    )

    num_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Device: {device}")
    print(f"Model parameters: {num_params:,}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    # 5. Resume training

    start_step = 0
    previous_elapsed = 0.0

    if args.resume_from is not None:
        start_step, previous_elapsed = load_training_checkpoint(
            args.resume_from,
            model,
            optimizer
        )

        if not 0 <= start_step < args.max_steps:
            raise ValueError(f"--max-steps must exceed checkpoint step {start_step}")
        print(f"Resumed from step {start_step} at {previous_elapsed:.2f}s")

    # 6. Prepare logging and checkpointing

    run_dir = prepare_run(args, start_step, num_params, len(train_data), len(val_data))
    print(f"Experiment directory: {run_dir}", flush=True)
    best = BestWeights(run_dir, args.resume_from, start_step)
    checkpoint_path = run_dir / "checkpoint.pt"
    log_path = run_dir / "training.csv"

    use_cuda = torch.device(device).type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    last_elapsed = previous_elapsed
    last_step = start_step
    model.train()

    # 7. Training loop
    with open(log_path, "a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)

        for step in range(start_step, args.max_steps):

            # 7.1 Update learning rate

            lr = cosine_lr(
                step,
                args.max_lr,
                args.min_lr,
                args.warmup_steps,
                args.max_steps
            )

            for group in optimizer.param_groups:
                group["lr"] = lr

            # 7.2 Sample a batch

            x, y = get_batch(
                train_data,
                args.batch_size,
                args.context_length,
                device
            )

            # 7.3 Forward pass

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = cross_entropy(logits, y)

            # 7.4 Backward pass

            loss.backward()
            del logits

            # 7.5 Gradient clipping

            gradient_clip(
                model.parameters(),
                args.max_grad_norm
            )

            # 7.6 Update parameters

            optimizer.step()

            iteration = step + 1
            is_last = iteration == args.max_steps

            # 7.7 Logging and evaluation

            should_eval = (
                iteration % args.eval_interval == 0
                or is_last
            )

            should_log = (
                iteration % args.log_interval == 0
                or should_eval
                or iteration % args.checkpoint_interval == 0
                or iteration == 1
            )

            if should_log:
                train_loss = loss.item()
                val_loss = None
                val_perplexity = None

                message = (
                    f"Step {iteration}/{args.max_steps} | "
                    f"LR: {lr:.3e} | "
                    f"Train loss: {train_loss:.4f}"
                )

                if should_eval:
                    val_loss = evaluate(
                        model,
                        val_data,
                        args.batch_size,
                        args.context_length,
                        device,
                        args.eval_batches
                    )

                    best.update(model, iteration, val_loss)
                    val_perplexity = (
                        math.exp(val_loss)
                        if val_loss < 709
                        else float("inf")
                    )

                    message += (
                        f" | Val loss: {val_loss:.4f}"
                        f" | PPL: {val_perplexity:.2f}"
                    )

                elapsed_time = previous_elapsed + (time.perf_counter() - start_time)
                tokens = (
                    iteration
                    * args.batch_size
                    * args.context_length
                )

                # End-to-end throughput includes validation and prior checkpoint I/O.
                interval_tokens = (iteration - last_step) * args.batch_size * args.context_length
                throughput = interval_tokens / max(elapsed_time - last_elapsed, 1e-9)
                last_step, last_elapsed = iteration, elapsed_time
                peak_gpu_mib = None
                if use_cuda:
                    peak_gpu_mib = torch.cuda.max_memory_allocated(device) / 1024**2
                    message += f" | Peak GPU: {peak_gpu_mib:.0f} MiB"

                message += f" | {throughput:,.0f} tokens/s | Time: {elapsed_time:.2f}s"

                print(message, flush=True)

                writer.writerow([
                    iteration,
                    tokens,
                    elapsed_time,
                    lr,
                    train_loss,
                    val_loss,
                    val_perplexity,
                    throughput,
                    peak_gpu_mib
                ])

                log_file.flush()

            # 7.8 Save checkpoint

            if (
                iteration % args.checkpoint_interval == 0
                or is_last
            ):
                pending = checkpoint_path.with_suffix(".tmp")
                save_checkpoint(
                    model,
                    optimizer,
                    iteration,
                    pending,
                    elapsed_time=previous_elapsed + (time.perf_counter() - start_time),
                )

                pending.replace(checkpoint_path)
                export_file(checkpoint_path, args.checkpoint_path)
                export_file(log_path, args.log_path)
                print(f"Checkpoint saved at step {iteration}", flush=True)

                # A plotting failure should never discard training progress.
                try:
                    plot_training(log_path)
                except (OSError, ValueError, ArithmeticError) as error:
                    print(f"Could not update training curves: {error}", flush=True)

    print("Training completed!")


if __name__ == "__main__":
    main()
