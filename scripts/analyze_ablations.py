"""Compare section 7.3 runs against one baseline using config.json and training.csv."""

import argparse
from pathlib import Path

if __package__:
    from .compare_experiments import COLORS, Run, draw_comparison, load_run, write_summary
else:
    from compare_experiments import COLORS, Run, draw_comparison, load_run, write_summary


GROUPS = {
    "no_rmsnorm": ("rmsnorm", "移除 RMSNorm"),
    "post_norm": ("norm_position", "Pre-Norm 与 Post-Norm"),
    "nope": ("position_embedding", "RoPE 与 NoPE"),
    "silu": ("ffn", "SwiGLU 与 SiLU"),
}
IGNORED = {
    "ablation", "run_name", "experiments_dir", "log_path", "checkpoint_path",
    "resume_from", "log_interval", "checkpoint_interval"
}


def load_experiments(root: Path, paths: list[Path], baseline: Path | None) -> list[Run]:
    explicit = bool(paths)
    if not paths:
        paths = [p for p in sorted(root.glob("*")) if (p / "training.csv").is_file()]
    if baseline:
        if baseline.name == "training.csv":
            baseline = baseline.parent
        paths = [baseline, *paths]

    runs = []
    seen = set()
    for path in paths:
        if path.name == "training.csv":
            path = path.parent
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        selected = baseline is not None and path.resolve() == baseline.resolve()
        try:
            run = load_run(path, "name")
            variant = run.args.get("ablation")
            if selected and variant is None:
                variant = "baseline"  # An explicitly selected section 7.2 run.
            if variant != "baseline" and variant not in GROUPS:
                raise ValueError(f"Unknown or missing ablation in {path}")
        except (OSError, KeyError, ValueError) as error:
            if selected or explicit:
                raise
            print(f"Skipped {path}: {error}")
            continue
        if selected and variant != "baseline":
            raise ValueError(f"{path} is labeled {variant}, not baseline")
        if baseline and not selected and variant == "baseline":
            continue
        run.summary.update(factor="ablation", value=variant, ablation=variant)
        runs.append(run)

    order = ["baseline", *GROUPS]
    runs.sort(key=lambda r: order.index(r.summary["ablation"]))
    if sum(r.summary["ablation"] == "baseline" for r in runs) != 1:
        raise ValueError("Select exactly one baseline with --baseline RUN_DIR")
    if len(runs) < 2:
        raise ValueError("No usable ablation runs found")
    for i, run in enumerate(runs):
        run.color = COLORS[i] if i < len(COLORS) else f"hsl({i * 137 % 360},65%,38%)"
    return runs


def measurements(run: Run) -> dict[int, float]:
    # Exclude the first non-finite step and any later observations.
    stop = run.summary["first_nonfinite_step"]
    return {
        int(row["tokens"]): row["val_loss"] for row in run.rows
        if row["val_loss"] is not None and (stop is None or row["step"] < stop)
    }


def compare_to_baseline(runs: list[Run]) -> None:
    base = runs[0]
    reference = measurements(base)
    for run in runs:
        # Match each variant separately so a failed run cannot shorten other comparisons.
        values = measurements(run)
        budget = max(reference.keys() & values.keys(), default=None)
        final = run.summary["final_val_loss"]
        base_final = base.summary["final_val_loss"]
        same_budget = run.summary["tokens"] == base.summary["tokens"]
        differences = {
            key for key in (base.args.keys() | run.args.keys()) - IGNORED
            if base.args.get(key) != run.args.get(key)
        }
        if run.summary["ablation"] == "silu":
            if run.args.get("d_model") and run.args.get("d_ff") == 4 * run.args["d_model"]:
                differences.discard("d_ff")
            else:
                differences.add("d_ff")

        run.summary.update(
            baseline_run=base.path.name,
            matched_tokens=budget,
            baseline_val_loss=reference.get(budget),
            matched_val_loss=values.get(budget),
            delta_val_loss=values[budget] - reference[budget] if budget is not None else None,
            delta_final_val_loss=final - base_final if (
                same_budget and final is not None and base_final is not None
            ) else None,
            differing_args=", ".join(sorted(differences))
        )


def fmt(value, spec=".5f") -> str:
    return format(value, spec) if value is not None else "—"


def write_report(runs: list[Run], output: Path, axis: str) -> None:
    base = runs[0]
    lines = [
        "# §7.3 消融实验", "",
        f"基线为 `{base.path.name}`。每组取与基线共同验证过的最大 token 数，"
        "只使用首次非有限损失之前的观测。Δ 为变体损失减去基线损失，负值表示变体损失更低。",
        "", "[全部曲线](overall.svg) · [原始指标及配置](summary.csv)", "",
        "| 运行 | 架构 | 状态 | 参数量 | 最终验证损失 | 最佳验证损失 | 共同 tokens | 基线损失 | 变体损失 | Δ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for run in runs:
        s = run.summary
        name = run.path.name.replace("|", r"\|")
        scores = [fmt(s[key]) for key in ("final_val_loss", "best_val_loss")]
        paired = [fmt(s["matched_tokens"], ","), fmt(s["baseline_val_loss"]),
                  fmt(s["matched_val_loss"]), fmt(s["delta_val_loss"], "+.5f")]
        cells = [name, s["ablation"], s["status"], fmt(s["num_params"], ","), *scores]
        lines.append("| " + " | ".join(cells + (paired if run is not base else ["—"] * 4)) + " |")

    lines += ["", "## 比较条件", "", "仅在两组均完成且总 token 数相同时计算最终损失差。"
              "共同验证点缺失时留空。不同训练设置可能影响结果。", ""]
    for run in runs:
        s = run.summary
        notes = []
        if s["differing_args"]:
            notes.append(f"与基线不同的配置包括 `{s['differing_args']}`")
        if s["first_nonfinite_step"] is not None:
            notes.append(f"第 {s['first_nonfinite_step']} 步首次记录到 NaN 或 Inf")
        if run is not base and s["matched_tokens"] is None:
            notes.append("没有与基线共同的有效验证点")
        if run is not base and s["tokens"] != base.summary["tokens"]:
            notes.append("累计训练 token 数与基线不同")
        if notes:
            lines.append(f"- `{run.path.name}` " + "。".join(notes) + "。")

    draw_comparison(runs, "ablation", axis, output / "overall.svg")
    for variant, (stem, title) in GROUPS.items():
        group = [r for r in runs if r.summary["ablation"] == variant]
        lines += ["", f"## {title}", ""]
        if not group:
            lines.append("暂无该组实验。")
            continue
        draw_comparison([base, *group], "ablation", axis, output / f"{stem}.svg")
        if variant == "no_rmsnorm" and all(
            r.args.get("max_lr") == base.args.get("max_lr") for r in group
        ):
            lines += ["本组没有测试其他峰值学习率，无法判断降低学习率能否改善训练稳定性。", ""]
        for run in group:
            s = run.summary
            delta = s["delta_final_val_loss"]
            if delta is not None:
                lines.append(f"- `{run.path.name}` 最终验证损失差为 {delta:+.5f}。")
            else:
                lines.append(f"- `{run.path.name}` 暂无相同训练量下的最终损失差。")
        lines += ["", f"![{title}]({stem}.svg)"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Run directories or training.csv paths")
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments/ablations"))
    parser.add_argument("--baseline", type=Path, help="Baseline run directory, including a prior section 7.2 run")
    parser.add_argument("--x-axis", choices=["step", "tokens", "elapsed_time"], default="tokens")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    try:
        runs = load_experiments(args.experiments_dir, args.runs, args.baseline)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    compare_to_baseline(runs)
    output = args.output_dir or args.experiments_dir / "comparisons" / "ablations"
    output.mkdir(parents=True, exist_ok=True)
    write_summary(runs, output / "summary.csv")
    write_report(runs, output, args.x_axis)
    print(f"Analyzed {len(runs)} runs. See {output / 'report.md'}")


if __name__ == "__main__":
    main()
