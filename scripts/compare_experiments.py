"""Compare named training runs using only config.json and training.csv."""

import argparse
import csv
import inspect
import json
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

if __package__:
    from .plot_training import BLUE, INK, MUTED, ORANGE, PURPLE, TEAL, draw_panel, label, number, text
else:
    from plot_training import BLUE, INK, MUTED, ORANGE, PURPLE, TEAL, draw_panel, label, number, text


COLORS = [BLUE, ORANGE, TEAL, PURPLE, "#BA337D", "#A47B05", "#367D9C", "#65513B"]
ALIASES = {"lr": "max_lr", "learning_rate": "max_lr", "batchsize": "batch_size", "bs": "batch_size"}


@dataclass
class Run:
    path: Path
    args: dict
    rows: list[dict]
    summary: dict
    color: str = ""


def load_run(path: Path, factor: str) -> Run:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    args = config["args"]
    if factor != "name" and factor not in args:
        raise ValueError(f"{path}: unknown config field {factor}")

    # 1. Preserve sparse validation measurements and breaks caused by NaN/Inf.
    rows = []
    invalid_step = None
    with open(path / "training.csv", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row = {key: number(raw.get(key)) for key in (
                "step", "tokens", "elapsed_time", "train_loss", "val_loss",
                "val_perplexity", "lr", "tokens_per_second", "peak_gpu_mib"
            )}
            for key in ("step", "tokens", "elapsed_time"):
                if row[key] is None or row[key] < 0:
                    raise ValueError(f"{path}: invalid {key} at line {len(rows) + 2}")
                if rows and (row[key] < rows[-1][key] or (key == "step" and row[key] == rows[-1][key])):
                    raise ValueError(f"{path}: out-of-order {key} at line {len(rows) + 2}")

            row["evaluated"] = bool(raw.get("val_loss"))
            if row["train_loss"] is None or (row["evaluated"] and row["val_loss"] is None):
                invalid_step = invalid_step or int(row["step"])
            if row["tokens_per_second"] is None:
                dt = row["elapsed_time"] - (rows[-1]["elapsed_time"] if rows else 0)
                if dt > 0:
                    row["tokens_per_second"] = (row["tokens"] - (rows[-1]["tokens"] if rows else 0)) / dt
            rows.append(row)

    if not rows:
        raise ValueError(f"{path}: no logged steps yet")

    # 2. Never substitute a historical minimum for the final validation loss.
    last = rows[-1]
    evaluations = [r for r in rows if r["evaluated"]]
    best = min((r for r in evaluations if r["val_loss"] is not None), key=lambda r: r["val_loss"], default={})
    latest = evaluations[-1] if evaluations else {}
    status = "complete"
    if invalid_step is not None:
        status = "non-finite"
    elif args.get("max_steps") is None:
        status = "unknown"
    elif last["step"] != args["max_steps"]:
        status = "partial"
    elif last["val_loss"] is None:
        status = "no final eval"

    summary = {
        "run": path.name,
        "num_params": config.get("num_params"),
        "factor": factor,
        "value": path.name if factor == "name" else args[factor],
        "status": status,
        "first_nonfinite_step": invalid_step,
        "last_step": int(last["step"]),
        "tokens": int(last["tokens"]),
        "elapsed_seconds": last["elapsed_time"],
        "last_train_loss": last["train_loss"],
        "last_val_step": int(latest["step"]) if latest else None,
        "last_val_loss": latest.get("val_loss"),
        "final_val_loss": last["val_loss"] if status == "complete" else None,
        "best_val_loss": best.get("val_loss"),
        "best_step": int(best["step"]) if best else None,
        "last_val_ppl": latest.get("val_perplexity"),
        "mean_tokens_per_second": last["tokens"] / last["elapsed_time"] if last["elapsed_time"] else None,
        "peak_gpu_mib": max((r["peak_gpu_mib"] for r in rows if r["peak_gpu_mib"] is not None), default=None),
        "path": str(path)
    }
    return Run(path, args, rows, summary)


def match_budget(runs: list[Run]) -> None:
    # Compare only actual validation observations at the same token count.
    measurements = [
        {int(r["tokens"]): r["val_loss"] for r in run.rows if r["val_loss"] is not None}
        for run in runs
    ]
    common = set(measurements[0])
    for values in measurements[1:]:
        common.intersection_update(values)
    budget = max(common, default=None)
    for run, values in zip(runs, measurements):
        run.summary["matched_tokens"] = budget
        run.summary["matched_val_loss"] = values.get(budget)
    if budget is None:
        print("No shared validation token count. Matched scores left blank.")
    else:
        print(f"Latest shared validation: {budget:,} tokens")


def write_summary(runs: list[Run], output: Path) -> None:
    keys = sorted(set().union(*(run.args for run in runs)))
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*runs[0].summary, *("arg_" + k for k in keys)])
        writer.writeheader()
        for run in runs:
            writer.writerow({**run.summary, **{"arg_" + k: v for k, v in run.args.items()}})


def display(value) -> str:
    if value is None:
        return "—"
    return label(value) if isinstance(value, float) else str(value)


def final_panel(runs: list[Run], factor: str) -> str:
    # Numeric sweeps use the actual parameter spacing. Other settings use categories.
    values = [run.summary["value"] for run in runs]
    numeric = all(type(v) in (float, int) for v in values)
    log_scale = numeric and factor in ("max_lr", "min_lr", "batch_size") and min(values) > 0
    categories = list(dict.fromkeys(values))
    scale = "log" if log_scale else "linear" if numeric else "category"

    def position(v):
        if log_scale:
            return math.log10(v)
        return v if numeric else categories.index(v)

    low, high = min(map(position, values)), max(map(position, values))

    def px(v):
        return 360 if low == high else 104 + 518 * (position(v) - low) / (high - low)

    parts = [
        '<rect width="660" height="314" rx="16" fill="white" stroke="#DCE5EC"/>',
        text(24, 35, "Final validation loss", 19, INK, 700),
        text(635, 35, f"{factor} · {scale}", 14, MUTED, 500, "end")
    ]
    complete = [run for run in runs if run.summary["final_val_loss"] is not None]
    if not complete:
        return "".join(parts) + text(330, 166, "No complete runs with a final evaluation", 15, MUTED, 400, "middle")

    scores = [r.summary["final_val_loss"] for r in complete]
    pad = (max(scores) - min(scores)) * 0.15 or 0.05
    bottom, top = max(0, min(scores) - pad), max(scores) + pad
    for i in range(5):
        y = 68 + 48 * i
        parts.append(f'<path d="M104 {y}h518" stroke="#E2EAF1"/>')
        parts.append(text(92, y + 5, label(top - i * (top - bottom) / 4), 13, MUTED, 400, "end"))

    previous = -100
    for value in categories:
        x = px(value)
        if x - previous >= 76:
            parts.append(text(x, 290, display(value)[:10], 13, MUTED, 400, "middle"))
            previous = x

    for run in complete:
        score = run.summary["final_val_loss"]
        x = px(run.summary["value"])
        y = 68 + 192 * (top - score) / (top - bottom)
        parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{run.color}" stroke="white" stroke-width="1.5">'
                     f'<title>{escape(run.path.name)} · {score:.6g}</title></circle>')
    return "".join(parts)


def draw_comparison(runs: list[Run], factor: str, axis: str, output: Path, target: float | None = None) -> None:
    # 1. The summary table doubles as the legend for all panels.
    offset = 208 + len(runs) * 38
    height = offset + 4 * 338 + 30
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="{height}" viewBox="0 0 1440 {height}">',
        f'<title>CS336 · {escape(factor)} comparison</title>',
        '<rect width="100%" height="100%" fill="#F2F6FA"/>',
        '<g font-family="Inter, DejaVu Sans, sans-serif">',
        '<rect width="1440" height="112" fill="#112B43"/>',
        text(48, 36, "CS336   /   EXPERIMENT COMPARISON", 14, "#87DCCD", 700),
        text(48, 84, factor.replace("_", " ").title(), 32, "white", 700),
        text(1392, 70, f"{len(runs)} RUNS   /   RAW MEASUREMENTS", 16, "white", 600, "end")
    ]
    columns = [
        ("value", "Setting", 448), ("status", "Status", 610), ("tokens", "Tokens", 764),
        ("final_val_loss", "Final val", 888), ("best_val_loss", "Best val", 1005),
        ("best_step", "Best step", 1120), ("mean_tokens_per_second", "Tokens/s", 1250),
        ("peak_gpu_mib", "GPU MiB", 1390)
    ]
    svg.append(text(75, 146, "Run", 14, MUTED, 700))
    for _, heading, x in columns:
        svg.append(text(x, 146, heading, 14, MUTED, 700, "end"))
    for i, run in enumerate(runs):
        y = 179 + 38 * i
        name = run.path.name
        svg.append(f'<circle cx="55" cy="{y-5}" r="7" fill="{run.color}"/>')
        svg.append(text(75, y, name if len(name) <= 26 else name[:23] + "...", 15, INK, 600))
        for key, _, x in columns:
            value = display(run.summary[key])
            svg.append(text(x, y, value[:13], 14, run.color if key == "value" else INK, 600, "end"))

    supports_target = "target" in inspect.signature(draw_panel).parameters
    if target is not None:
        style = "Dashed line" if supports_target else "Gray line"
        svg.append(text(1392, 96, f"{style} · validation target {target:g}", 14, "#87DCCD", 500, "end"))

    # 2. Always show validation by step, total tokens and wall time.
    axes = {"step": "Step", "tokens": "Tokens", "elapsed_time": "Seconds"}
    panels = [
        ("Training loss", "train_loss", axis),
        ("Validation loss", "val_loss", axis),
        *(("Validation loss", "val_loss", key) for key in axes if key != axis),
        ("Validation perplexity", "val_perplexity", axis),
        ("Learning rate", "lr", axis),
        ("Throughput · tokens/s", "tokens_per_second", axis)
    ]
    for i, (title, metric, key) in enumerate(panels):
        xmax = max(run.rows[-1][key] for run in runs)
        series = []
        for run in runs:
            points = [
                (row[key], row[metric]) for row in run.rows
                if not metric.startswith("val_") or row["evaluated"]
            ]
            series.append((run.color, points))
        options = {}
        if metric == "val_loss" and target is not None:
            if supports_target:
                options["target"] = target
            else:
                # Older plot_training.py only accepts ordinary data series.
                series.insert(0, (MUTED, [(0, target), (xmax, target)]))
        svg.append(draw_panel(
            48 + 684 * (i % 2), offset + 338 * (i // 2), title, axes[key], series,
            xmax, zero=metric in ("lr", "tokens_per_second"),
            **options
        ))

    svg.append(f'<g transform="translate(732,{offset + 1014})">{final_panel(runs, factor)}</g>')
    svg.append(text(48, height - 22, "Final scores include only completed runs with finite losses. See summary.csv for all settings.", 14, MUTED))
    svg.append("</g></svg>")
    output.write_text("\n".join(svg), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Run directories or training.csv paths")
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--match", default="*", help="Directory glob when no explicit runs are given")
    parser.add_argument("--group-by", "--factor", default="max_lr", help="Any config.args key, or name")
    parser.add_argument("--x-axis", choices=["step", "tokens", "elapsed_time"], default="tokens")
    parser.add_argument("--target-loss", type=float, help="Optional reference line on validation curves")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.target_loss is not None and (not math.isfinite(args.target_loss) or args.target_loss < 0):
        parser.error("--target-loss must be finite and nonnegative")
    factor = args.group_by.replace("-", "_")
    factor = ALIASES.get(factor, factor)
    if not factor.isidentifier():
        parser.error("Use a config key such as max_lr or batch_size")
    paths = args.runs or [
        p for p in sorted(args.experiments_dir.glob(args.match))
        if p.is_dir() and (p / "training.csv").is_file()
    ]
    runs = []
    seen = set()
    for path in paths:
        if path.is_file() and path.name == "training.csv":
            path = path.parent
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        try:
            runs.append(load_run(path, factor))
        except (OSError, KeyError, ValueError) as exc:
            if args.runs:
                parser.error(f"{path}: {exc}")
            print(f"Skipped {path}: {exc}")

    if not runs:
        parser.error("No usable experiments found")
    runs.sort(key=lambda r: (isinstance(r.summary["value"], (str, type(None))),
                             r.summary["value"] if r.summary["value"] is not None else ""))
    for i, run in enumerate(runs):
        run.color = COLORS[i] if i < len(COLORS) else f"hsl({(i * 137) % 360},65%,38%)"

    # 3. Flag confounding settings rather than silently ranking unlike experiments.
    ignored = {"run_name", "experiments_dir", "checkpoint_path", "log_path", factor}
    differing = [
        k for k in sorted(set().union(*(r.args for r in runs)) - ignored)
        if len({str(r.args.get(k)) for r in runs}) > 1
    ]
    if differing:
        print("Other varying settings:", ", ".join(differing))
    if len({r.summary["tokens"] for r in runs}) > 1:
        print("Warning: unequal token counts. Compare validation at matched token counts.")
    match_budget(runs)
    for run in runs:
        print(f'{run.path.name}: {factor}={run.summary["value"]}  {run.summary["status"]}  '
              f'final_val={display(run.summary["final_val_loss"])}  best_val={display(run.summary["best_val_loss"])}')

    output = args.output_dir or args.experiments_dir / "comparisons" / factor
    output.mkdir(parents=True, exist_ok=True)
    write_summary(runs, output / "summary.csv")
    draw_comparison(runs, factor, args.x_axis, output / "comparison.svg", args.target_loss)
    print(f"Saved {output / 'comparison.svg'} and {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
