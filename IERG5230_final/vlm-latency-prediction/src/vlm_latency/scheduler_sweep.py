from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .scheduler_sim import SimConfig, generate_workload, load_sample_pool, simulate, task_metrics


PROFILES = {
    "balanced": (0.35, 0.45, 0.20),
    "urgency_medium": (0.25, 0.60, 0.15),
    "urgency_high": (0.20, 0.70, 0.10),
}
RB_VALUES = [60, 70, 80, 90, 100, 120]
PHASE_SPREAD_VALUES = [0.0, 10.0, 20.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep DDL-aware scheduler parameters.")
    parser.add_argument("--latency-csv", type=Path, required=True)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prediction-column", default="pred_lstm_enhanced_ms")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def plot_sweep(results: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    scatter = None
    for axis, profile in zip(axes, PROFILES):
        subset = results[results["profile"] == profile]
        scatter = axis.scatter(
            subset["baseline_satisfaction_pct"],
            subset["satisfaction_gain_pp"],
            c=subset["rb_per_slot"],
            s=45 + 18 * subset["e2e_reduction_ms"].clip(lower=0),
            cmap="viridis",
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
        )
        for _, row in subset.iterrows():
            axis.annotate(f"p{int(row.phase_spread_ms)}", (row.baseline_satisfaction_pct, row.satisfaction_gain_pp), fontsize=6, alpha=0.7)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(profile)
        axis.set_xlabel("Baseline satisfaction (%)")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("DDL-aware satisfaction gain (percentage points)")
    fig.suptitle("Scheduler parameter sweep (marker size ∝ E2E reduction)")
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.13, top=0.88, wspace=0.15)
    if scatter is not None:
        color_axis = fig.add_axes([0.91, 0.18, 0.015, 0.62])
        fig.colorbar(scatter, cax=color_axis, label="RB per slot")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    latency = pd.read_csv(args.latency_csv, usecols=["latency_ms"])
    mean_vlm = float(latency["latency_ms"].mean())
    pool = load_sample_pool(args.latency_csv, args.predictions_csv, args.prediction_column)
    base = SimConfig(
        baseline_mean_vlm_ms=mean_vlm,
        prediction_column=args.prediction_column,
        seed=args.seed,
    )

    rows: list[dict[str, float | str]] = []
    for profile, weights in PROFILES.items():
        for phase_spread in PHASE_SPREAD_VALUES:
            for rb_per_slot in RB_VALUES:
                config = replace(
                    base,
                    rb_per_slot=rb_per_slot,
                    initial_phase_spread_ms=phase_spread,
                    weight_backlog=weights[0],
                    weight_urgency=weights[1],
                    weight_pf=weights[2],
                )
                trial_metrics: list[dict[str, float | str]] = []
                for trial in range(args.trials):
                    workload = generate_workload(pool, config, args.seed + trial)
                    for algorithm in ["no_prediction", "ddl_aware"]:
                        trial_metrics.append({"algorithm": algorithm, **task_metrics(simulate(workload, config, algorithm))})
                metrics = pd.DataFrame(trial_metrics).groupby("algorithm").mean(numeric_only=True)
                baseline = metrics.loc["no_prediction"]
                aware = metrics.loc["ddl_aware"]
                rows.append(
                    {
                        "profile": profile,
                        "weight_backlog": weights[0],
                        "weight_urgency": weights[1],
                        "weight_pf": weights[2],
                        "phase_spread_ms": phase_spread,
                        "rb_per_slot": rb_per_slot,
                        "baseline_mean_e2e_ms": float(baseline["mean_e2e_ms"]),
                        "ddl_aware_mean_e2e_ms": float(aware["mean_e2e_ms"]),
                        "e2e_reduction_ms": float(baseline["mean_e2e_ms"] - aware["mean_e2e_ms"]),
                        "baseline_satisfaction_pct": float(baseline["task_satisfaction_pct"]),
                        "ddl_aware_satisfaction_pct": float(aware["task_satisfaction_pct"]),
                        "satisfaction_gain_pp": float(aware["task_satisfaction_pct"] - baseline["task_satisfaction_pct"]),
                    }
                )

    results = pd.DataFrame(rows)
    results["eligible"] = results["baseline_satisfaction_pct"].between(10.0, 60.0)
    results["selection_score"] = results["satisfaction_gain_pp"] + 0.10 * results["e2e_reduction_ms"].clip(lower=0)
    results = results.sort_values(["eligible", "selection_score"], ascending=[False, False]).reset_index(drop=True)
    results.to_csv(output_dir / "parameter_sweep.csv", index=False)
    plot_sweep(results, output_dir / "parameter_sweep.png")

    eligible = results[results["eligible"]]
    best = eligible.iloc[0] if len(eligible) else results.iloc[0]
    top = results.head(12)
    report = f"""# 调度参数扫描

扫描范围：RB/slot={RB_VALUES}，初始相位范围={PHASE_SPREAD_VALUES} ms，权重配置={json.dumps(PROFILES, ensure_ascii=False)}。每个点先运行 {args.trials} 次配对 trial。筛选规则是基线满足率处于 10%–60%，然后最大化 `满足率增益 + 0.1×E2E降低(ms)`。

## 推荐点

```json
{json.dumps(best.to_dict(), ensure_ascii=False, indent=2)}
```

## 前12个点

{top.to_markdown(index=False, floatfmt=".3f")}

推荐点必须再运行30次配对 trial 才作为最终结果；本扫描只用于选工作区间。
"""
    (output_dir / "parameter_sweep_report.md").write_text(report, encoding="utf-8")
    (output_dir / "sweep_base_config.json").write_text(json.dumps(asdict(base), ensure_ascii=False, indent=2), encoding="utf-8")
    print(top.to_string(index=False))
    print(f"Sweep written to {output_dir}")


if __name__ == "__main__":
    main()
