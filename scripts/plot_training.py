"""Render training.csv as a standalone SVG without a GUI or a plotting dependency."""

import argparse
import csv
import math
from html import escape
from pathlib import Path


INK = "#152C43"
MUTED = "#526A80"
BLUE = "#235FC8"
ORANGE = "#C7521A"
TEAL = "#00796B"
PURPLE = "#7450B5"


def number(value: str | None) -> float | None:
    if not value:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def label(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < 0.001 or abs(value) >= 1e7:
        return f"{value:.2e}"
    return f"{value:,.5g}"


def text(x, y, value, size=14, color=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>'
    )


def draw_panel(
    x: int,
    y: int,
    title: str,
    axis: str,
    series: list,
    xmax: float,
    zero: bool = False,
    target: float | None = None
) -> str:
    # 1. Use a common scale for training and validation measurements.
    elements = [
        f'<g transform="translate({x},{y})">',
        '<rect width="660" height="314" rx="16" fill="white" stroke="#DCE5EC"/>',
        text(24, 35, title, 19, INK, 700),
        text(634, 34, axis, 14, MUTED, 500, "end")
    ]
    values = [v for _, points in series for _, v in points if v is not None]
    if not values:
        elements.append(text(330, 171, "No measurements yet", 16, MUTED, 400, "middle"))
        return "".join(elements) + "</g>"

    if target is not None:
        values.append(target)
    low, high = min(values), max(values)
    margin = (high - low) * 0.09 or abs(high) * 0.05 or 0.1
    low = 0 if zero else max(0, low - margin)
    high += margin
    xmax = xmax or 1
    left, top, width, height = 104, 69, 520, 194

    # 2. Draw horizontal grid lines and evenly spaced axis ticks.
    for i in range(5):
        py = top + height * i / 4
        tick = high - (high - low) * i / 4
        elements.append(f'<path d="M{left} {py}h{width}" stroke="#E2EAF1"/>')
        elements.append(text(left - 12, py + 5, label(tick), 13, MUTED, 400, "end"))

    divisions = min(4, int(xmax)) if axis == "Step" else 4
    for i in range(divisions + 1):
        tick = xmax * i / divisions
        if axis == "Step":
            tick = round(tick)
        px = left + width * tick / xmax
        elements.append(text(px, 290, label(tick), 13, MUTED, 400, "middle"))

    if target is not None:
        py = top + height * (high - target) / (high - low)
        elements.append(f'<path d="M{left} {py}h{width}" stroke="{MUTED}" stroke-dasharray="6 4"/>')

    # 3. Keep raw observations. Non-finite values break the line.
    for color, points in series:
        path = []
        markers = []
        previous = False
        for i, (position, value) in enumerate(points):
            if value is None:
                previous = False
                continue
            px = left + width * position / xmax
            py = top + height * (high - value) / (high - low)
            path.append(f'{"L" if previous else "M"}{px:.2f} {py:.2f}')
            if len(points) <= 40 or not previous or i == len(points) - 1 or points[i + 1][1] is None:
                markers.append(
                    f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.6" fill="{color}" '
                    f'stroke="white" stroke-width="1.2"><title>{axis} {position:g} · {value:.6g}</title></circle>'
                )
            previous = True
        if path:
            elements.append(
                f'<path d="{" ".join(path)}" fill="none" stroke="{color}" '
                'stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>'
            )
        elements.extend(markers)

    return "".join(elements) + "</g>"


def plot_training(csv_path: Path) -> Path:
    if csv_path.suffix.lower() != ".csv":
        raise ValueError("Expected a CSV file")

    # 1. Read only logged observations. Empty validation fields are unscheduled steps.
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No training records in CSV")

    steps = [int(row["step"]) for row in rows]
    times = [float(row["elapsed_time"]) for row in rows]
    tokens = [int(row["tokens"]) for row in rows]
    time_scale, unit = 1, "Seconds"
    if times[-1] >= 3600:
        time_scale, unit = 3600, "Hours"
    elif times[-1] >= 60:
        time_scale, unit = 60, "Minutes"
    elapsed = [t / time_scale for t in times]

    def points(key, positions=steps):
        return [
            (pos, number(row[key]))
            for pos, row in zip(positions, rows)
            if row.get(key) not in (None, "")
        ]

    def losses(positions):
        return [(BLUE, points("train_loss", positions)), (ORANGE, points("val_loss", positions))]

    evaluations = points("val_loss")
    validation = [(loss, step) for step, loss in evaluations if loss is not None]
    best = min(validation) if validation else None
    throughput = points("tokens_per_second")
    if not throughput:
        # Also accept the original seven-column CSV format.
        throughput = [
            (steps[i], (tokens[i] - tokens[i - 1]) / (times[i] - times[i - 1]))
            for i in range(1, len(rows)) if times[i] > times[i - 1]
        ]
    gpu = points("peak_gpu_mib")
    invalid = sum(
        bool(row.get(key)) and number(row[key]) is None
        for row in rows for key in ("train_loss", "val_loss", "val_perplexity")
    )

    # 2. Header and summary
    name = csv_path.parent.resolve().name
    title = name if len(name) <= 36 else name[:33] + "..."
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1320" viewBox="0 0 1440 1320">',
        f'<title>{escape(name)} · Training metrics</title>',
        '<rect width="1440" height="1320" fill="#F2F6FA"/>',
        '<g font-family="Inter, DejaVu Sans, sans-serif" font-variant-numeric="tabular-nums">',
        '<rect width="1440" height="136" fill="#112B43"/>',
        text(48, 43, "CS336   /   TRAINING REPORT", 15, "#87DCCD", 700),
        text(48, 97, title, 32, "white", 700),
        text(1390, 47, f"STEP  {steps[-1]:,}     /     {tokens[-1]:,} TOKENS", 17, "white", 600, "end"),
        text(1390, 93, f"Elapsed   {times[-1]:,.2f} s", 16, "#C6D6E4", 400, "end")
    ]
    summary = [
        ("TRAIN LOSS", rows[-1]["train_loss"], BLUE),
        ("VALIDATION LOSS", evaluations[-1][1] if evaluations else None, ORANGE),
        (f"BEST VAL  /  STEP {best[1]:,}" if best else "BEST VAL", best[0] if best else None, TEAL),
        ("MEAN TOKENS / S", tokens[-1] / times[-1] if times[-1] else None, PURPLE)
    ]
    for i, (key, value, color) in enumerate(summary):
        pos = 50 + 342 * i
        formatted = "—" if value is None else f"{float(value):,.5g}"
        svg.append(text(pos, 170, key, 13, MUTED, 700))
        svg.append(text(pos, 208, formatted, 28, color, 700))

    # 3. Compare loss by both gradient step and wall-clock time.
    panels = [
        ("Cross-entropy loss", "Step", losses(steps), steps[-1], False),
        ("Cross-entropy loss", unit, losses(elapsed), elapsed[-1], False),
        ("Validation perplexity", "Step", [(ORANGE, points("val_perplexity"))], steps[-1], False),
        ("Learning rate", "Step", [(PURPLE, points("lr"))], steps[-1], True),
        ("Throughput · tokens/s", "Step", [(TEAL, throughput)], steps[-1], True),
        ("Peak GPU memory · MiB", "Step", [(BLUE, gpu)], steps[-1], True) if gpu else
        ("Processed tokens", unit, [(BLUE, list(zip(elapsed, tokens)))], elapsed[-1], True)
    ]
    for i, (title, axis, series, xmax, zero) in enumerate(panels):
        svg.append(draw_panel(48 + 684 * (i % 2), 262 + 338 * (i // 2), title, axis, series, xmax, zero))

    svg.extend([
        text(50, 244, "●  Training loss", 15, BLUE, 600),
        text(225, 244, "●  Validation loss", 15, ORANGE, 600),
        text(1390, 244, f"{invalid} non-finite values" if invalid else "Raw observations · no smoothing",
             14, ORANGE if invalid else MUTED, 500, "end"),
        text(50, 1293, f"Source  /  {csv_path.name}     ·     {len(rows):,} logged steps", 14, MUTED),
        text(1390, 1293, "Throughput includes evaluation and checkpoint overhead", 14, MUTED, 400, "end"),
        "</g></svg>"
    ])

    output = csv_path.with_suffix(".svg")
    pending = output.with_suffix(".svg.tmp")
    pending.write_text("\n".join(svg), encoding="utf-8")
    pending.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    print(plot_training(parser.parse_args().csv_path))
