import pandas as pd

from vlm_latency.scheduler_sim import SimConfig, Task, simulate, task_metrics


def make_task(task_id: int, ue_id: int, arrival: int, rb: int, actual: float, predicted: float) -> Task:
    return Task(
        task_id=task_id,
        ue_id=ue_id,
        frame_id=task_id,
        arrival_ms=arrival,
        source_request_id=task_id,
        image_name=f"{task_id}.jpg",
        file_bytes=rb * 500,
        required_rb=rb,
        remaining_rb=rb,
        actual_vlm_ms=actual,
        predicted_vlm_ms=predicted,
    )


def test_all_tasks_complete_even_when_late() -> None:
    config = SimConfig(num_ues=2, rb_per_slot=5, allocation_quantum_rb=1)
    workload = [
        make_task(0, 0, 0, 20, 120.0, 110.0),
        make_task(1, 1, 0, 20, 80.0, 80.0),
    ]
    result = simulate(workload, config, "ddl_aware")
    assert len(result) == 2
    assert result["downlink_end_ms"].notna().all()
    assert (~result["met_ddl"]).any()


def test_ddl_budget_uses_prediction_and_fixed_downlink() -> None:
    config = SimConfig(num_ues=1, rb_per_slot=10, baseline_mean_vlm_ms=70.0)
    workload = [make_task(0, 0, 0, 1, 60.0, 70.0)]
    aware = simulate(workload, config, "ddl_aware").iloc[0]
    baseline = simulate(workload, config, "no_prediction").iloc[0]
    assert aware["ul_budget_ms"] == 25.0
    assert baseline["ul_budget_ms"] == 25.0


def test_metrics_count_late_tasks() -> None:
    frame = pd.DataFrame({"e2e_latency_ms": [90.0, 110.0], "ul_latency_ms": [5.0, 10.0], "met_ddl": [True, False]})
    metrics = task_metrics(frame)
    assert metrics["task_count"] == 2
    assert metrics["task_satisfaction_pct"] == 50.0
