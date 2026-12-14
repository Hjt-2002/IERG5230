from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


@dataclass
class SimConfig:
    num_ues: int = 10
    fps_per_ue: float = 10.0
    arrival_duration_ms: int = 2000
    ddl_ms: float = 100.0
    downlink_ms: float = 5.0
    baseline_mean_vlm_ms: float = 83.975207
    slot_ms: int = 1
    rb_per_slot: int = 120
    bits_per_rb_slot: int = 4000
    allocation_quantum_rb: int = 5
    arrival_jitter_ms: float = 2.0
    initial_phase_spread_ms: float = 0.0
    pf_time_constant_slots: float = 100.0
    weight_backlog: float = 0.20
    weight_urgency: float = 0.70
    weight_pf: float = 0.10
    seed: int = 42
    prediction_column: str = "pred_lstm_enhanced_ms"


@dataclass
class Task:
    task_id: int
    ue_id: int
    frame_id: int
    arrival_ms: int
    source_request_id: int
    image_name: str
    file_bytes: int
    required_rb: int
    remaining_rb: int
    actual_vlm_ms: float
    predicted_vlm_ms: float
    ul_budget_ms: float = math.nan
    ul_deadline_ms: float = math.nan
    first_ul_ms: float = math.nan
    ul_end_ms: float = math.nan
    inference_start_ms: float = math.nan
    inference_end_ms: float = math.nan
    downlink_start_ms: float = math.nan
    downlink_end_ms: float = math.nan
    ul_intervals: list[list[float]] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate multi-UE DDL-aware uplink scheduling.")
    parser.add_argument("--latency-csv", type=Path, required=True)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prediction-column", default="pred_lstm_enhanced_ms")
    parser.add_argument("--num-ues", type=int, default=10)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--duration-ms", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rb-per-slot", type=int, default=120)
    parser.add_argument("--bits-per-rb", type=int, default=4000)
    parser.add_argument("--gantt-window-ms", type=int, default=500)
    parser.add_argument("--baseline-mean-vlm-ms", type=float, help="Baseline constant; defaults to mean latency in --latency-csv")
    parser.add_argument("--weight-backlog", type=float, default=0.20)
    parser.add_argument("--weight-urgency", type=float, default=0.70)
    parser.add_argument("--weight-pf", type=float, default=0.10)
    parser.add_argument("--phase-spread-ms", type=float, default=0.0)
    parser.add_argument("--arrival-jitter-ms", type=float, default=2.0)
    return parser.parse_args()


def load_sample_pool(latency_csv: Path, predictions_csv: Path, prediction_column: str) -> pd.DataFrame:
    latency = pd.read_csv(latency_csv)
    predictions = pd.read_csv(predictions_csv)
    required_prediction_columns = {"request_id", prediction_column}
    missing_prediction = required_prediction_columns - set(predictions.columns)
    if missing_prediction:
        raise ValueError(f"Predictions CSV is missing columns: {sorted(missing_prediction)}")
    required_latency_columns = {"request_id", "image_name", "file_bytes", "latency_ms"}
    missing_latency = required_latency_columns - set(latency.columns)
    if missing_latency:
        raise ValueError(f"Latency CSV is missing columns: {sorted(missing_latency)}")
    pool = predictions[["request_id", prediction_column]].merge(
        latency[["request_id", "image_name", "file_bytes", "latency_ms"]],
        on="request_id",
        how="inner",
        validate="one_to_one",
    )
    if len(pool) < 30:
        raise ValueError("At least 30 paired measured/predicted samples are required")
    return pool.reset_index(drop=True)


def generate_workload(pool: pd.DataFrame, config: SimConfig, seed: int) -> list[Task]:
    rng = np.random.default_rng(seed)
    period_ms = 1000.0 / config.fps_per_ue
    frame_count = int(math.floor(config.arrival_duration_ms / period_ms))
    tasks: list[Task] = []
    task_id = 0
    for ue_id in range(config.num_ues):
        phase = float(rng.uniform(0.0, config.initial_phase_spread_ms))
        for frame_id in range(frame_count):
            jitter = float(rng.uniform(-config.arrival_jitter_ms, config.arrival_jitter_ms))
            arrival = max(0, int(round(phase + frame_id * period_ms + jitter)))
            sample = pool.iloc[int(rng.integers(0, len(pool)))]
            file_bytes = int(sample["file_bytes"])
            required_rb = int(math.ceil(file_bytes * 8 / config.bits_per_rb_slot))
            tasks.append(
                Task(
                    task_id=task_id,
                    ue_id=ue_id,
                    frame_id=frame_id,
                    arrival_ms=arrival,
                    source_request_id=int(sample["request_id"]),
                    image_name=str(sample["image_name"]),
                    file_bytes=file_bytes,
                    required_rb=required_rb,
                    remaining_rb=required_rb,
                    actual_vlm_ms=float(sample["latency_ms"]),
                    predicted_vlm_ms=float(sample[config.prediction_column]),
                )
            )
            task_id += 1
    return sorted(tasks, key=lambda task: (task.arrival_ms, task.ue_id, task.frame_id))


def _append_ul_interval(task: Task, slot_start: float, slot_end: float) -> None:
    if task.ul_intervals and abs(task.ul_intervals[-1][1] - slot_start) < 1e-9:
        task.ul_intervals[-1][1] = slot_end
    elif not task.ul_intervals or task.ul_intervals[-1][0] != slot_start:
        task.ul_intervals.append([slot_start, slot_end])


def _priority_components(
    buffers: dict[int, list[Task]],
    average_rate: np.ndarray,
    now_ms: float,
) -> dict[int, tuple[float, float, float]]:
    active_ues = [ue for ue, tasks in buffers.items() if tasks]
    if not active_ues:
        return {}
    backlogs = {ue: float(sum(task.remaining_rb for task in buffers[ue])) for ue in active_ues}
    remaining = {ue: min(task.ul_deadline_ms for task in buffers[ue]) - now_ms for ue in active_ues}
    urgency_raw = {
        ue: 1.0 / max(remaining[ue], 1.0) + max(-remaining[ue], 0.0) / 10.0
        for ue in active_ues
    }
    pf_raw = {ue: 1.0 / max(float(average_rate[ue]), 0.1) for ue in active_ues}
    backlog_max = max(backlogs.values())
    urgency_max = max(urgency_raw.values())
    pf_max = max(pf_raw.values())
    return {
        ue: (
            backlogs[ue] / max(backlog_max, 1e-9),
            urgency_raw[ue] / max(urgency_max, 1e-9),
            pf_raw[ue] / max(pf_max, 1e-9),
        )
        for ue in active_ues
    }


def simulate(workload: list[Task], config: SimConfig, algorithm: str) -> pd.DataFrame:
    if algorithm not in {"ddl_aware", "no_prediction"}:
        raise ValueError(algorithm)
    tasks = copy.deepcopy(workload)
    for task in tasks:
        if algorithm == "ddl_aware":
            # The predicted air budget contains UL + fixed DL; reserve the fixed DL here.
            task.ul_budget_ms = config.ddl_ms - task.predicted_vlm_ms - config.downlink_ms
        else:
            # Baseline has no per-image predictor and uses one global mean VLM latency.
            task.ul_budget_ms = config.ddl_ms - config.baseline_mean_vlm_ms - config.downlink_ms
        task.ul_deadline_ms = task.arrival_ms + task.ul_budget_ms

    pending = sorted(tasks, key=lambda task: (task.arrival_ms, task.task_id))
    next_pending = 0
    buffers: dict[int, list[Task]] = {ue: [] for ue in range(config.num_ues)}
    average_rate = np.full(config.num_ues, config.rb_per_slot / config.num_ues, dtype=np.float64)
    completed = 0
    now_ms = 0
    max_slots = config.arrival_duration_ms + 100_000

    while completed < len(tasks):
        while next_pending < len(pending) and pending[next_pending].arrival_ms <= now_ms:
            task = pending[next_pending]
            buffers[task.ue_id].append(task)
            next_pending += 1

        if not any(buffers.values()):
            if next_pending >= len(pending):
                break
            now_ms = max(now_ms + config.slot_ms, pending[next_pending].arrival_ms)
            continue

        served_this_slot = np.zeros(config.num_ues, dtype=np.float64)
        rbs_left = config.rb_per_slot
        served_task_ids: set[int] = set()
        while rbs_left > 0 and any(buffers.values()):
            components = _priority_components(buffers, average_rate, now_ms)
            priorities = {
                ue: config.weight_backlog * values[0]
                + config.weight_urgency * values[1]
                + config.weight_pf * values[2]
                for ue, values in components.items()
            }
            selected_ue = max(priorities, key=lambda ue: (priorities[ue], -ue))
            task = min(buffers[selected_ue], key=lambda item: (item.ul_deadline_ms, item.arrival_ms, item.task_id))
            served = min(config.allocation_quantum_rb, rbs_left, task.remaining_rb)
            task.remaining_rb -= served
            rbs_left -= served
            served_this_slot[selected_ue] += served
            served_task_ids.add(task.task_id)
            if math.isnan(task.first_ul_ms):
                task.first_ul_ms = float(now_ms)
            if task.remaining_rb <= 0:
                task.ul_end_ms = float(now_ms + config.slot_ms)
                task.inference_start_ms = task.ul_end_ms
                task.inference_end_ms = task.inference_start_ms + task.actual_vlm_ms
                task.downlink_start_ms = task.inference_end_ms
                task.downlink_end_ms = task.downlink_start_ms + config.downlink_ms
                buffers[selected_ue].remove(task)
                completed += 1

        for task_id in served_task_ids:
            task = next(item for item in tasks if item.task_id == task_id)
            _append_ul_interval(task, float(now_ms), float(now_ms + config.slot_ms))

        alpha = min(1.0, 1.0 / config.pf_time_constant_slots)
        average_rate = (1.0 - alpha) * average_rate + alpha * served_this_slot
        now_ms += config.slot_ms
        if now_ms > max_slots:
            raise RuntimeError("Simulation exceeded safety horizon; check radio capacity")

    if completed != len(tasks):
        raise RuntimeError(f"Only {completed}/{len(tasks)} tasks completed")
    rows: list[dict[str, Any]] = []
    for task in sorted(tasks, key=lambda item: item.task_id):
        row = asdict(task)
        row["algorithm"] = algorithm
        row["ul_intervals_json"] = json.dumps(task.ul_intervals)
        del row["ul_intervals"]
        row["ul_latency_ms"] = task.ul_end_ms - task.arrival_ms
        row["e2e_latency_ms"] = task.downlink_end_ms - task.arrival_ms
        row["met_ddl"] = row["e2e_latency_ms"] <= config.ddl_ms
        row["prediction_error_ms"] = task.actual_vlm_ms - task.predicted_vlm_ms
        rows.append(row)
    return pd.DataFrame(rows)


def task_metrics(tasks: pd.DataFrame) -> dict[str, float]:
    return {
        "task_count": float(len(tasks)),
        "mean_e2e_ms": float(tasks["e2e_latency_ms"].mean()),
        "p95_e2e_ms": float(tasks["e2e_latency_ms"].quantile(0.95)),
        "mean_ul_ms": float(tasks["ul_latency_ms"].mean()),
        "p95_ul_ms": float(tasks["ul_latency_ms"].quantile(0.95)),
        "task_satisfaction_pct": float(tasks["met_ddl"].mean() * 100.0),
    }


def plot_metric_comparison(summary: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    labels = summary["algorithm"].replace({"no_prediction": "No prediction", "ddl_aware": "DDL-aware"})
    colors = ["#9e9e9e" if name == "no_prediction" else "#1976d2" for name in summary["algorithm"]]
    axes[0].bar(labels, summary["mean_e2e_ms_mean"], yerr=summary["mean_e2e_ms_std"], color=colors, capsize=5)
    axes[0].set_ylabel("Mean E2E latency (ms)")
    axes[0].set_title("E2E latency (30 paired trials)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(labels, summary["task_satisfaction_pct_mean"], yerr=summary["task_satisfaction_pct_std"], color=colors, capsize=5)
    axes[1].set_ylabel("Tasks meeting 100 ms DDL (%)")
    axes[1].set_title("Task satisfaction rate")
    axes[1].set_ylim(0, 100)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _draw_task_stages(axis, row: pd.Series, y: float, height: float = 0.68) -> None:
    intervals = json.loads(row["ul_intervals_json"])
    for start, end in intervals:
        axis.broken_barh([(start, end - start)], (y - height / 2, height), facecolors="#1976d2")
    axis.broken_barh(
        [(row["inference_start_ms"], row["inference_end_ms"] - row["inference_start_ms"])],
        (y - height / 2, height),
        facecolors="#f57c00",
    )
    axis.broken_barh(
        [(row["downlink_start_ms"], row["downlink_end_ms"] - row["downlink_start_ms"])],
        (y - height / 2, height),
        facecolors="#388e3c",
    )
    axis.plot(row["arrival_ms"] + 100.0, y, marker="|", color="#d32f2f", markersize=7, markeredgewidth=1.1)


def plot_full_gantt(tasks: pd.DataFrame, config: SimConfig, algorithm: str, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(16, 7.5))
    for _, row in tasks.iterrows():
        _draw_task_stages(axis, row, float(row["ue_id"]), height=0.60)
    axis.set_yticks(range(config.num_ues), [f"UE {ue}" for ue in range(config.num_ues)])
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("UE")
    axis.set_title(f"All-frame timeline — {algorithm.replace('_', ' ')}")
    axis.grid(axis="x", alpha=0.2)
    axis.legend(
        handles=[
            Patch(color="#1976d2", label="Uplink allocation"),
            Patch(color="#f57c00", label="VLM inference"),
            Patch(color="#388e3c", label="Downlink (5 ms)"),
            plt.Line2D([0], [0], marker="|", color="#d32f2f", linestyle="", markersize=9, label="100 ms DDL"),
        ],
        loc="upper right",
        ncol=4,
    )
    axis.set_xlim(0, max(config.arrival_duration_ms, float(tasks["downlink_end_ms"].max())) + 10)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_zoomed_comparison(
    baseline: pd.DataFrame,
    ddl_aware: pd.DataFrame,
    window_ms: int,
    output: Path,
) -> None:
    selected_ids = baseline.loc[baseline["arrival_ms"] < window_ms, "task_id"].tolist()
    baseline_zoom = baseline.set_index("task_id").loc[selected_ids].sort_values(["ue_id", "frame_id"])
    ddl_zoom = ddl_aware.set_index("task_id").loc[selected_ids].sort_values(["ue_id", "frame_id"])
    labels = [f"UE{int(row.ue_id):02d}-F{int(row.frame_id):02d}" for _, row in baseline_zoom.iterrows()]
    height = max(12.0, 0.27 * len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(18, height), sharey=True)
    for axis, frame, title in [
        (axes[0], baseline_zoom, "No prediction"),
        (axes[1], ddl_zoom, "DDL-aware"),
    ]:
        for y, (_, row) in enumerate(frame.iterrows()):
            _draw_task_stages(axis, row, float(y), height=0.68)
        axis.set_xlabel("Time (ms)")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.2)
        axis.set_xlim(0, max(window_ms + 120, float(frame["downlink_end_ms"].max()) + 5))
    axes[0].set_yticks(range(len(labels)), labels, fontsize=6)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("UE-frame")
    fig.suptitle(f"Per-frame UL → VLM → DL timeline (arrivals before {window_ms} ms)", y=0.997)
    fig.legend(
        handles=[
            Patch(color="#1976d2", label="Uplink allocation"),
            Patch(color="#f57c00", label="VLM inference"),
            Patch(color="#388e3c", label="Downlink (5 ms)"),
            plt.Line2D([0], [0], marker="|", color="#d32f2f", linestyle="", markersize=9, label="100 ms DDL"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.978),
        ncol=4,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.952])
    fig.savefig(output, dpi=170)
    plt.close(fig)


def write_report(
    output_dir: Path,
    config: SimConfig,
    trial_count: int,
    trial_frame: pd.DataFrame,
    summary: pd.DataFrame,
    representative: dict[str, dict[str, float]],
) -> None:
    ordered = summary.set_index("algorithm")
    base = ordered.loc["no_prediction"]
    aware = ordered.loc["ddl_aware"]
    latency_delta = aware["mean_e2e_ms_mean"] - base["mean_e2e_ms_mean"]
    satisfaction_gain = aware["task_satisfaction_pct_mean"] - base["task_satisfaction_pct_mean"]
    paired = trial_frame.pivot(index="trial", columns="algorithm", values=["mean_e2e_ms", "task_satisfaction_pct"])
    paired_latency = paired["mean_e2e_ms"]["ddl_aware"] - paired["mean_e2e_ms"]["no_prediction"]
    paired_satisfaction = paired["task_satisfaction_pct"]["ddl_aware"] - paired["task_satisfaction_pct"]["no_prediction"]
    latency_ci95 = 1.96 * float(paired_latency.std(ddof=1)) / math.sqrt(len(paired_latency))
    satisfaction_ci95 = 1.96 * float(paired_satisfaction.std(ddof=1)) / math.sqrt(len(paired_satisfaction))
    config_table = pd.DataFrame(
        [
            ("UE 数", config.num_ues),
            ("每 UE 帧率", f"{config.fps_per_ue} fps"),
            ("到达窗口", f"{config.arrival_duration_ms} ms"),
            ("每次 trial 帧数", config.num_ues * int(config.arrival_duration_ms / (1000.0 / config.fps_per_ue))),
            ("DDL", f"{config.ddl_ms} ms"),
            ("下行", f"固定 {config.downlink_ms} ms"),
            ("无预测基线VLM估计", f"固定均值 {config.baseline_mean_vlm_ms:.3f} ms"),
            ("时隙", f"{config.slot_ms} ms"),
            ("每时隙 RB", config.rb_per_slot),
            ("每 RB-slot 载荷", f"{config.bits_per_rb_slot} bit"),
            ("初始相位范围", f"0–{config.initial_phase_spread_ms} ms（近同步相机）"),
            ("逐帧到达抖动", f"±{config.arrival_jitter_ms} ms"),
            ("优先级权重", f"backlog={config.weight_backlog}, urgency={config.weight_urgency}, PF={config.weight_pf}"),
            ("预测列", config.prediction_column),
            ("VLM worker", "无限并行（隔离上行调度效果）"),
            ("超时策略", "继续完成，不丢帧"),
        ],
        columns=["参数", "取值"],
    )
    summary_columns = [
        "algorithm",
        "mean_e2e_ms_mean",
        "mean_e2e_ms_std",
        "p95_e2e_ms_mean",
        "mean_ul_ms_mean",
        "task_satisfaction_pct_mean",
        "task_satisfaction_pct_std",
    ]
    report = f"""# 多 UE DDL-aware 上行调度仿真报告

## 参数

{config_table.to_markdown(index=False)}

图片长度直接折算为

```text
required_RB = ceil(file_bytes × 8 / {config.bits_per_rb_slot})
```

DDL-aware 先计算空口预算，再扣除固定下行，得到上行完成预算：

```text
air_budget = 100 - predicted_VLM_latency
UL_budget  = air_budget - 5
```

无预测基线对所有图片使用同一个实测均值：`UL_budget = 100 - {config.baseline_mean_vlm_ms:.3f} - 5 = {config.ddl_ms - config.baseline_mean_vlm_ms - config.downlink_ms:.3f} ms`。两种算法除此以外完全相同。每个时隙按以下三项归一化加权选择 UE：

```text
priority = {config.weight_backlog} × normalized_total_buffer_RB
         + {config.weight_urgency} × normalized_deadline_urgency
         + {config.weight_pf} × normalized_PF_factor
```

其中 backlog 是该 UE buffer 内所有帧剩余 RB 之和；urgency 使用 buffer 内最早上行截止时间；`PF_factor = 1 / EMA(served_RB_per_slot)`，EMA 时间常数为 100 个时隙。UE 内部选择上行完成截止时间最早的帧。超时任务继续占用资源，直至完成上行、VLM 推理和固定 5 ms 下行。

## {trial_count} 次配对 Monte Carlo 结果

{summary[summary_columns].to_markdown(index=False, floatfmt=".3f")}

- DDL-aware 相对无预测算法的平均 E2E 变化：{latency_delta:+.3f} ms，配对均值的近似 95% CI 为 ±{latency_ci95:.3f} ms。
- 任务满足率变化：{satisfaction_gain:+.3f} 个百分点，配对均值的近似 95% CI 为 ±{satisfaction_ci95:.3f} 个百分点。
- DDL-aware 在 {int((paired_latency < 0).sum())}/{len(paired_latency)} 次 trial 中降低了平均 E2E；在 {int((paired_satisfaction > 0).sum())}/{len(paired_satisfaction)} 次 trial 中提高了任务满足率。

## 代表性 trial

```json
{json.dumps(representative, ensure_ascii=False, indent=2)}
```

`gantt_no_prediction.png` 和 `gantt_ddl_aware.png` 覆盖全部 UE、全部帧；`gantt_per_frame_comparison.png` 将前一段时间内每个 `UE-frame` 单独放在一行，蓝/橙/绿分别表示实际上行 RB 分配、VLM 推理和固定下行，红色竖线是该帧的 100 ms E2E DDL。

## 边界条件

1. VLM 推理采用无限并行 worker，因此没有服务器排队；这是为了单独评价上行调度。单 GPU 串行场景必须把 VLM queueing time 加入预测目标。
2. 仿真从第一阶段测试集有放回抽取 `(图片字节数, 真实VLM时延, LSTM预测)` 三元组，保持预测误差与真实时延的配对关系。
3. PF 未建模无线衰落；所有 RB 的有效载荷相同，PF 因子体现长期已服务 RB 的反比公平性。
4. 绝对数值依赖 RB 载荷、帧率、UE 数和同步程度；脚本参数均可修改。
"""
    (output_dir / "simulation_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    weight_sum = args.weight_backlog + args.weight_urgency + args.weight_pf
    if not math.isclose(weight_sum, 1.0, abs_tol=1e-9):
        raise ValueError(f"Priority weights must sum to 1.0, got {weight_sum}")
    config = SimConfig(
        num_ues=args.num_ues,
        fps_per_ue=args.fps,
        arrival_duration_ms=args.duration_ms,
        rb_per_slot=args.rb_per_slot,
        bits_per_rb_slot=args.bits_per_rb,
        seed=args.seed,
        prediction_column=args.prediction_column,
        weight_backlog=args.weight_backlog,
        weight_urgency=args.weight_urgency,
        weight_pf=args.weight_pf,
        initial_phase_spread_ms=args.phase_spread_ms,
        arrival_jitter_ms=args.arrival_jitter_ms,
    )
    if args.baseline_mean_vlm_ms is None:
        latency_values = pd.read_csv(args.latency_csv, usecols=["latency_ms"])["latency_ms"]
        config.baseline_mean_vlm_ms = float(latency_values.mean())
    else:
        config.baseline_mean_vlm_ms = float(args.baseline_mean_vlm_ms)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pool = load_sample_pool(args.latency_csv, args.predictions_csv, config.prediction_column)

    trial_rows: list[dict[str, Any]] = []
    representative_frames: dict[str, pd.DataFrame] = {}
    representative_metrics: dict[str, dict[str, float]] = {}
    for trial in range(args.trials):
        seed = args.seed + trial
        workload = generate_workload(pool, config, seed)
        for algorithm in ["no_prediction", "ddl_aware"]:
            tasks = simulate(workload, config, algorithm)
            metrics = task_metrics(tasks)
            trial_rows.append({"trial": trial, "seed": seed, "algorithm": algorithm, **metrics})
            if trial == 0:
                representative_frames[algorithm] = tasks
                representative_metrics[algorithm] = metrics

    trials = pd.DataFrame(trial_rows)
    trials.to_csv(output_dir / "monte_carlo_trials.csv", index=False)
    paired = trials.pivot(index="trial", columns="algorithm", values=["mean_e2e_ms", "task_satisfaction_pct"])
    paired_output = pd.DataFrame(
        {
            "trial": paired.index,
            "e2e_delta_ddl_minus_baseline_ms": paired["mean_e2e_ms"]["ddl_aware"] - paired["mean_e2e_ms"]["no_prediction"],
            "satisfaction_delta_ddl_minus_baseline_pp": paired["task_satisfaction_pct"]["ddl_aware"]
            - paired["task_satisfaction_pct"]["no_prediction"],
        }
    )
    paired_output.to_csv(output_dir / "paired_differences.csv", index=False)
    metric_columns = ["mean_e2e_ms", "p95_e2e_ms", "mean_ul_ms", "p95_ul_ms", "task_satisfaction_pct"]
    summary = trials.groupby("algorithm")[metric_columns].agg(["mean", "std"]).reset_index()
    summary.columns = ["algorithm"] + [f"{metric}_{stat}" for metric, stat in summary.columns.tolist()[1:]]
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)

    for algorithm, frame in representative_frames.items():
        frame.to_csv(output_dir / f"tasks_{algorithm}.csv", index=False)
        plot_full_gantt(frame, config, algorithm, output_dir / f"gantt_{algorithm}.png")
    plot_zoomed_comparison(
        representative_frames["no_prediction"],
        representative_frames["ddl_aware"],
        args.gantt_window_ms,
        output_dir / "gantt_per_frame_comparison.png",
    )
    plot_metric_comparison(summary, output_dir / "metric_comparison.png")
    (output_dir / "simulation_config.json").write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output_dir, config, args.trials, trials, summary, representative_metrics)
    print(summary.to_string(index=False))
    print(f"Simulation outputs written to {output_dir}")


if __name__ == "__main__":
    main()
