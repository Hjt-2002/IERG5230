"""Bin the shared-Qwen replay by finish time.

Model phrases and generate times stay the cached laptop measurements.
Pixel checks and phrase similarity are timed again while the traces are built.
"""

from __future__ import annotations

import json

import numpy as np

import eval_clients
import policy

BINS = 8
OUT_NAME = "clients_timeline.json"


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q, method="linear")), 1)


def _client_summary(rows: list[dict]) -> list[dict]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["client"]), []).append(row)
    summary = []
    for client in sorted(grouped):
        chosen = grouped[client]
        latencies = [float(item["latency_ms"]) for item in chosen]
        waits = [float(item["wait_ms"]) for item in chosen]
        worst = max(chosen, key=lambda item: float(item["latency_ms"]))
        summary.append(
            {
                "client": client,
                "clips": len(chosen),
                "median_ms": _percentile(latencies, 50),
                "p95_ms": _percentile(latencies, 95),
                "max_ms": round(float(worst["latency_ms"]), 1),
                "max_wait_ms": round(float(worst["wait_ms"]), 1),
                "max_finish_s": round(float(worst["finish_ms"]) / 1000, 1),
                "mean_wait_ms": round(sum(waits) / len(waits), 1),
            }
        )
    return summary


def _windows(rows: list[dict], bins: int = BINS) -> list[dict]:
    end = max(float(item["finish_ms"]) for item in rows)
    width = end / bins
    clients = sorted({int(item["client"]) for item in rows})
    windows = []
    for index in range(bins):
        lo = index * width
        hi = end if index == bins - 1 else (index + 1) * width
        per_client = []
        for client in clients:
            chosen = [
                item
                for item in rows
                if int(item["client"]) == client and lo <= float(item["finish_ms"]) <= hi
                and (index == bins - 1 or float(item["finish_ms"]) < hi)
            ]
            latencies = [float(item["latency_ms"]) for item in chosen]
            waits = [float(item["wait_ms"]) for item in chosen]
            per_client.append(
                {
                    "client": client,
                    "clips": len(chosen),
                    "p95_ms": _percentile(latencies, 95),
                    "max_ms": round(max(latencies), 1) if latencies else None,
                    "median_ms": _percentile(latencies, 50),
                    "mean_wait_ms": round(sum(waits) / len(waits), 1) if waits else None,
                }
            )
        present = [item for item in per_client if item["p95_ms"] is not None]
        if present:
            slowest = max(present, key=lambda item: item["p95_ms"])
            fastest = min(present, key=lambda item: item["p95_ms"])
            slowest_client = slowest["client"]
            slowest_p95 = slowest["p95_ms"]
            fastest_client = fastest["client"]
            fastest_p95 = fastest["p95_ms"]
            spread = round(slowest_p95 / fastest_p95, 3) if fastest_p95 else None
        else:
            slowest_client = None
            slowest_p95 = None
            fastest_client = None
            fastest_p95 = None
            spread = None
        windows.append(
            {
                "index": index,
                "start_s": round(lo / 1000, 1),
                "end_s": round(hi / 1000, 1),
                "slowest_client": slowest_client,
                "slowest_p95_ms": slowest_p95,
                "fastest_client": fastest_client,
                "fastest_p95_ms": fastest_p95,
                "p95_spread": spread,
                "clients": per_client,
            }
        )
    return windows


def main() -> None:
    eval_clients._self_check()
    payload = {
        "bins": BINS,
        "binning": "Equal slices of the run, by the moment each clip finishes.",
        "seed": 0,
        "confidence": policy.CONFIDENCE_DEFAULT,
        "similarity": policy.SIM_THRESHOLD,
        "datasets": [],
    }
    for dataset in ("ucf101", "hmdb51"):
        print(f"{dataset}: building traces", flush=True)
        traces = eval_clients.build_traces(dataset)
        dataset_report = {"dataset": dataset, "policies": []}
        for policy_name, field in (("hybrid", "hybrid"), ("qwen", "qwen")):
            jobs = [{**item[field], "label": item["label"]} for item in traces]
            counts = []
            for count in eval_clients.CLIENTS:
                result = eval_clients.simulate_queue(eval_clients.assign(jobs, count, 0))
                rows = result["rows"]
                windows = _windows(rows)
                worst_window = max(windows, key=lambda item: item["p95_spread"] or 0)
                clients = _client_summary(rows)
                worst_clip = max(clients, key=lambda item: item["max_ms"])
                counts.append(
                    {
                        "clients": count,
                        "makespan_s": round(result["makespan_ms"] / 1000, 1),
                        "max_p95_spread": worst_window["p95_spread"],
                        "max_spread_window_s": [worst_window["start_s"], worst_window["end_s"]],
                        "max_spread_clients": [worst_window["fastest_client"], worst_window["slowest_client"]],
                        "worst_clip_client": worst_clip["client"],
                        "worst_clip_ms": worst_clip["max_ms"],
                        "worst_clip_finish_s": worst_clip["max_finish_s"],
                        "client_p95_min_ms": min(item["p95_ms"] for item in clients),
                        "client_p95_max_ms": max(item["p95_ms"] for item in clients),
                        "clients_overall": clients,
                        "windows": windows,
                    }
                )
                print(
                    f"{dataset} {policy_name} clients={count} "
                    f"spread={worst_window['p95_spread']} worst={worst_clip['max_ms']}ms "
                    f"client={worst_clip['client']} at {worst_clip['max_finish_s']}s",
                    flush=True,
                )
            dataset_report["policies"].append({"policy": policy_name, "counts": counts})
        payload["datasets"].append(dataset_report)
    dest = eval_clients.OUT / OUT_NAME
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
