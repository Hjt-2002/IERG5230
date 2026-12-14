from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import HistoryLSTMRegressor


BASIC_CURRENT = ["width", "height", "pixel_count", "file_bytes"]
ENHANCED_CURRENT = [
    "width",
    "height",
    "pixel_count",
    "aspect_ratio",
    "file_bytes",
    "bytes_per_pixel",
    "brightness_mean",
    "brightness_std",
    "entropy",
    "edge_density",
    "colorfulness",
    "feature_extract_ms",
    "gpu_util_pct",
    "gpu_mem_util_pct",
    "gpu_mem_used_mb",
    "gpu_temp_c",
]
BASIC_HISTORY = ["latency_ms"]
ENHANCED_HISTORY = [
    "latency_ms",
    "generate_ms",
    "preprocess_ms",
    "output_tokens",
    "gpu_util_pct",
    "gpu_mem_util_pct",
    "gpu_temp_c",
]


@dataclass
class SequenceData:
    history: np.ndarray
    current: np.ndarray
    target: np.ndarray
    target_indices: np.ndarray
    tabular: np.ndarray
    tabular_names: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate VLM latency predictors.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--semantic-npz", type=Path, help="Optional MobileNet embeddings from vlm-embed")
    parser.add_argument("--semantic-components", type=int, default=32)
    parser.add_argument("--semantic-cost-meta", type=Path, help="Optional batch=1 semantic extraction benchmark metadata")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fill_missing(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        finite = result[column].replace([np.inf, -np.inf], np.nan)
        median = finite.median()
        result[column] = finite.fillna(0.0 if pd.isna(median) else median)
    return result


def build_sequences(frame: pd.DataFrame, history_len: int, history_columns: list[str], current_columns: list[str]) -> SequenceData:
    required = sorted(set(history_columns + current_columns + ["latency_ms"]))
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    clean = fill_missing(frame, required)
    histories: list[np.ndarray] = []
    currents: list[np.ndarray] = []
    targets: list[float] = []
    target_indices: list[int] = []
    tabular_rows: list[np.ndarray] = []
    summary_names: list[str] = []
    for name in history_columns:
        summary_names.extend([f"hist_{name}_last", f"hist_{name}_mean", f"hist_{name}_std", f"hist_{name}_min", f"hist_{name}_max", f"hist_{name}_slope"])
    for index in range(history_len, len(clean)):
        history = clean.iloc[index - history_len : index][history_columns].to_numpy(dtype=np.float32)
        current = clean.iloc[index][current_columns].to_numpy(dtype=np.float32)
        summaries: list[float] = []
        time_axis = np.arange(history_len, dtype=np.float32)
        for column_index in range(len(history_columns)):
            values = history[:, column_index]
            slope = float(np.polyfit(time_axis, values, 1)[0]) if history_len > 1 else 0.0
            summaries.extend([float(values[-1]), float(values.mean()), float(values.std()), float(values.min()), float(values.max()), slope])
        histories.append(history)
        currents.append(current)
        targets.append(float(clean.iloc[index]["latency_ms"]))
        target_indices.append(index)
        tabular_rows.append(np.concatenate([current, np.asarray(summaries, dtype=np.float32)]))
    return SequenceData(
        history=np.stack(histories),
        current=np.stack(currents),
        target=np.asarray(targets, dtype=np.float32),
        target_indices=np.asarray(target_indices, dtype=np.int64),
        tabular=np.stack(tabular_rows),
        tabular_names=current_columns + summary_names,
    )


def chronological_split(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if count < 30:
        raise ValueError("At least 30 sequence samples are required")
    train_end = int(count * 0.70)
    val_end = int(count * 0.85)
    indices = np.arange(count)
    return indices[:train_end], indices[train_end:val_end], indices[val_end:]


class ArrayStandardizer:
    def fit(self, values: np.ndarray) -> "ArrayStandardizer":
        self.mean = values.mean(axis=0, keepdims=True)
        self.std = values.std(axis=0, keepdims=True)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


def train_lstm(
    data: SequenceData,
    split: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    patience: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train_idx, val_idx, test_idx = split
    history_scaler = ArrayStandardizer().fit(data.history[train_idx].reshape(-1, data.history.shape[-1]))
    current_scaler = ArrayStandardizer().fit(data.current[train_idx])
    target_mean = float(data.target[train_idx].mean())
    target_std = float(data.target[train_idx].std())
    target_std = target_std if target_std > 1e-8 else 1.0

    history_scaled = history_scaler.transform(data.history.reshape(-1, data.history.shape[-1])).reshape(data.history.shape).astype(np.float32)
    current_scaled = current_scaler.transform(data.current).astype(np.float32)
    target_scaled = ((data.target - target_mean) / target_std).astype(np.float32)

    def dataset(indices: np.ndarray) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(history_scaled[indices]),
            torch.from_numpy(current_scaled[indices]),
            torch.from_numpy(target_scaled[indices]),
        )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(dataset(train_idx), batch_size=batch_size, shuffle=True, generator=generator)
    model = HistoryLSTMRegressor(data.history.shape[-1], data.current.shape[-1], hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_function = nn.HuberLoss(delta=1.0)
    best_state = copy.deepcopy(model.state_dict())
    best_val_mae = float("inf")
    best_epoch = 0
    stale = 0

    def predict(indices: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.inference_mode():
            history = torch.from_numpy(history_scaled[indices]).to(device)
            current = torch.from_numpy(current_scaled[indices]).to(device)
            scaled = model(history, current).cpu().numpy()
        return scaled * target_std + target_mean

    for epoch in range(1, epochs + 1):
        model.train()
        for history_batch, current_batch, target_batch in train_loader:
            history_batch = history_batch.to(device)
            current_batch = current_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(history_batch, current_batch), target_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        validation_mae = mean_absolute_error(data.target[val_idx], predict(val_idx))
        if validation_mae < best_val_mae - 1e-4:
            best_val_mae = float(validation_mae)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    val_predictions = predict(val_idx)
    test_predictions = predict(test_idx)
    training_info = {"best_epoch": best_epoch, "best_validation_mae_ms": best_val_mae}
    return val_predictions, test_predictions, training_info


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = actual - predicted
    absolute = np.abs(error)
    return {
        "mae_ms": float(mean_absolute_error(actual, predicted)),
        "rmse_ms": float(math.sqrt(mean_squared_error(actual, predicted))),
        "mape_pct": float(np.mean(absolute / np.maximum(np.abs(actual), 1e-6)) * 100.0),
        "r2": float(r2_score(actual, predicted)),
        "abs_error_p90_ms": float(np.quantile(absolute, 0.90)),
        "abs_error_p95_ms": float(np.quantile(absolute, 0.95)),
        "underprediction_rate_pct": float(np.mean(predicted < actual) * 100.0),
    }


def conformal_margin(actual: np.ndarray, predicted: np.ndarray, coverage: float = 0.95) -> float:
    residuals = actual - predicted
    n = len(residuals)
    quantile = min(1.0, math.ceil((n + 1) * coverage) / n)
    try:
        return max(0.0, float(np.quantile(residuals, quantile, method="higher")))
    except TypeError:
        return max(0.0, float(np.quantile(residuals, quantile, interpolation="higher")))


def fit_tabular(data: SequenceData, split: tuple[np.ndarray, np.ndarray, np.ndarray], kind: str, seed: int):
    train_idx, val_idx, test_idx = split
    if kind == "ridge":
        estimator = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30))),
            transformer=StandardScaler(),
        )
    elif kind == "hist_gbr":
        estimator = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=seed,
        )
    else:
        raise ValueError(kind)
    estimator.fit(data.tabular[train_idx], data.target[train_idx])
    return estimator, estimator.predict(data.tabular[val_idx]), estimator.predict(data.tabular[test_idx])


def add_semantic_features(
    frame: pd.DataFrame,
    data: SequenceData,
    split: tuple[np.ndarray, np.ndarray, np.ndarray],
    semantic_npz: Path,
    component_count: int,
) -> tuple[SequenceData, dict[str, Any]]:
    archive = np.load(semantic_npz)
    embedding_by_id = {int(request_id): embedding for request_id, embedding in zip(archive["request_id"], archive["embedding"])}
    request_ids = frame.iloc[data.target_indices]["request_id"].to_numpy()
    missing = [int(request_id) for request_id in request_ids if int(request_id) not in embedding_by_id]
    if missing:
        raise ValueError(f"Semantic embedding file is missing {len(missing)} request IDs, e.g. {missing[:5]}")
    raw = np.stack([embedding_by_id[int(request_id)] for request_id in request_ids]).astype(np.float32)
    train_idx, _, _ = split
    components = min(component_count, len(train_idx) - 1, raw.shape[1])
    pca = PCA(n_components=components, whiten=True, random_state=42)
    pca.fit(raw[train_idx])
    reduced = pca.transform(raw).astype(np.float32)
    names = [f"mobilenet_pc_{index:02d}" for index in range(components)]
    augmented = SequenceData(
        history=data.history,
        current=np.concatenate([data.current, reduced], axis=1),
        target=data.target,
        target_indices=data.target_indices,
        tabular=np.concatenate([data.tabular, reduced], axis=1),
        tabular_names=data.tabular_names + names,
    )
    info = {
        "source": str(semantic_npz.resolve()),
        "raw_embedding_dim": int(raw.shape[1]),
        "pca_components": components,
        "pca_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "pca_fit_scope": "training split only",
    }
    return augmented, info


def evaluate_model(
    name: str,
    actual_val: np.ndarray,
    pred_val: np.ndarray,
    actual_test: np.ndarray,
    pred_test: np.ndarray,
) -> tuple[dict[str, Any], float, np.ndarray]:
    margin = conformal_margin(actual_val, pred_val, coverage=0.95)
    upper = pred_test + margin
    metrics: dict[str, Any] = {"model": name, **regression_metrics(actual_test, pred_test)}
    metrics["safety_margin_95_ms"] = margin
    metrics["test_upper_coverage_pct"] = float(np.mean(actual_test <= upper) * 100.0)
    metrics["mean_reserved_vlm_ms"] = float(upper.mean())
    return metrics, margin, upper


def plot_results(predictions: pd.DataFrame, metrics: pd.DataFrame, output_dir: Path) -> None:
    deployable = metrics[metrics["deployable"]].copy() if "deployable" in metrics else metrics
    model_order = deployable.sort_values("mae_ms")["model"].tolist()
    best_models = model_order[: min(4, len(model_order))]

    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(predictions["request_id"], predictions["actual_ms"], color="black", linewidth=1.5, label="Actual")
    for model in best_models:
        axis.plot(predictions["request_id"], predictions[f"pred_{model}_ms"], linewidth=1.0, alpha=0.85, label=model)
    axis.set_xlabel("Request ID (chronological test split)")
    axis.set_ylabel("VLM latency (ms)")
    axis.set_title("Measured and predicted VLM service latency")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "prediction_timeseries.png", dpi=180)
    plt.close(fig)

    columns = 2
    rows = math.ceil(len(best_models) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(9, 4.2 * rows), squeeze=False)
    lower = float(predictions["actual_ms"].min())
    upper = float(predictions["actual_ms"].max())
    for axis, model in zip(axes.ravel(), best_models):
        predicted = predictions[f"pred_{model}_ms"]
        lower_model = min(lower, float(predicted.min()))
        upper_model = max(upper, float(predicted.max()))
        axis.scatter(predictions["actual_ms"], predicted, s=14, alpha=0.65)
        axis.plot([lower_model, upper_model], [lower_model, upper_model], "k--", linewidth=1)
        axis.set_title(model)
        axis.set_xlabel("Actual (ms)")
        axis.set_ylabel("Predicted (ms)")
        axis.grid(alpha=0.2)
    for axis in axes.ravel()[len(best_models) :]:
        axis.axis("off")
    fig.suptitle("Actual vs. predicted latency")
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5.5))
    for model in model_order:
        errors = np.sort(np.abs(predictions["actual_ms"] - predictions[f"pred_{model}_ms"]).to_numpy())
        cdf = np.arange(1, len(errors) + 1) / len(errors)
        axis.plot(errors, cdf, label=model)
    axis.set_xlabel("Absolute error (ms)")
    axis.set_ylabel("Empirical CDF")
    axis.set_title("Prediction error CDF")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "error_cdf.png", dpi=180)
    plt.close(fig)


def write_report(
    output_dir: Path,
    input_csv: Path,
    frame: pd.DataFrame,
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    history: int,
    training_info: dict[str, Any],
) -> None:
    deployable = metrics[metrics["deployable"]].sort_values("mae_ms")
    best = deployable.iloc[0]
    oracle_rows = metrics[~metrics["deployable"]]
    oracle = oracle_rows.iloc[0] if len(oracle_rows) else None
    table = metrics.sort_values("mae_ms").to_markdown(index=False, floatfmt=".3f")
    latency = frame["latency_ms"]
    enhanced = metrics.loc[metrics["model"] == "lstm_enhanced"].iloc[0]
    basic = metrics.loc[metrics["model"] == "lstm_basic"].iloc[0]
    relative_gain = (basic["mae_ms"] - enhanced["mae_ms"]) / basic["mae_ms"] * 100.0
    best_name = str(best["model"])
    positive_budget = float((predictions[f"safe_air_budget_{best_name}_ms"] > 0).mean() * 100.0)
    token_correlation = float(frame["latency_ms"].corr(frame["output_tokens"]))
    pixel_correlation = float(frame["latency_ms"].corr(frame["pixel_count"]))
    oracle_paragraph = ""
    if oracle is not None:
        oracle_paragraph = f"""
## Oracle 消融（不可部署）

把“当前请求实际生成的 token 数”加入 Ridge 后，MAE={oracle['mae_ms']:.3f} ms、R²={oracle['r2']:.3f}。这个量在 VLM 完成前未知，因此该行 `deployable=False`，不能供调度器使用；它只用于定位误差来源。真实数据中 `output_tokens` 与总时延的相关系数为 {token_correlation:.3f}，而原图 `pixel_count` 的相关系数只有 {pixel_correlation:.3f}。这说明最值得增加的输入是一个部署时可用的**输出长度先验**：例如由 UE 上的轻量 MobileNet/CLIP embedding 预测 caption token 数，或使用 VLM/服务端提供的解码长度先验。训练这个先验时同样必须做时间切分或 out-of-fold 预测，不能把真实 token 数直接泄漏给时延模型。
"""
    semantic_paragraph = ""
    semantic_rows = metrics.loc[metrics["model"] == "lstm_semantic"]
    if len(semantic_rows):
        semantic = semantic_rows.iloc[0]
        semantic_gain = (enhanced["mae_ms"] - semantic["mae_ms"]) / enhanced["mae_ms"] * 100.0
        cost_info = training_info.get("semantic_cost_benchmark", {})
        cost_sentence = ""
        if cost_info:
            cost_ms = float(cost_info["mean_ms_per_image_at_batch_size"])
            cost_sentence = f"本机另行按 batch=1、排除模型加载和 {cost_info.get('warmup_iterations_excluded', 0)} 次 warm-up 测得语义特征开销为 {cost_ms:.3f} ms/图（包含图片解码和预处理）。这个开销大于它带来的 MAE 改善，因此若放在服务器关键路径上并不划算。"
        semantic_paragraph = f"""
## 语义特征消融（可部署）

在浅层增强特征之外加入 MobileNetV3-Small embedding，并且只在 training split 上拟合 32 维 PCA 后，`lstm_semantic` 的测试 MAE={semantic['mae_ms']:.3f} ms、R²={semantic['r2']:.3f}；相对 `lstm_enhanced` 的 MAE 改善为 {semantic_gain:.2f}%。这说明语义内容有帮助，但它仍不能准确预知自回归输出长度。{cost_sentence} 因而更合理的部署方式是在 UE 上传前计算，或在服务器排队期间计算；若在关键路径上计算，必须把特征提取耗时计入端到端预算。
"""
    stage_names = ["decode_ms", "preprocess_ms", "h2d_ms", "generate_ms", "text_decode_ms"]
    stage_lines = "\n".join(f"- `{name}` mean={frame[name].mean():.3f} ms" for name in stage_names)
    report = f"""# VLM 时延预测实验报告

## 实验概要

- 数据文件：`{input_csv.name}`
- 真实测量请求数：{len(frame)}
- 历史窗口：最近 {history} 个已完成请求
- 时序划分：70% train / 15% validation / 15% test
- 真实 VLM 服务时延：mean={latency.mean():.3f} ms，P50={latency.quantile(0.5):.3f} ms，P95={latency.quantile(0.95):.3f} ms，max={latency.max():.3f} ms
- 服务时延自身超过 100 ms 的请求比例：{(latency > 100).mean() * 100:.1f}%（尚未计入上下行空口时延）

各阶段均值：

{stage_lines}

## 测试集结果

{table}

测试集 MAE 最低的是 **{best['model']}**（MAE={best['mae_ms']:.3f} ms，RMSE={best['rmse_ms']:.3f} ms，R²={best['r2']:.3f}）。

增强 LSTM 相对基础 LSTM 的 MAE 改善为 {relative_gain:.2f}%。提升很小，说明当前的浅层图像复杂度特征只能补充 JPEG 解码/预处理信息，仍无法可靠判断自回归 caption 会生成多少 token。

`safety_margin_95_ms` 不是随意指定的固定裕量，而是用 validation 的单侧残差做 finite-sample quantile calibration。调度时使用 `prediction + margin`，其在 test 上的覆盖率为 `test_upper_coverage_pct`。点预测 MAE 较小并不保证低估风险较低，因此 DDL 调度应优先检查覆盖率和平均预留量。

使用最优可部署模型及其 95% 安全裕量时，测试请求中只有 {positive_budget:.1f}% 得到正的 `100 - reserved_vlm_ms` 空口预算。这不是调度器失败，而是表明当前 BLIP 配置很难满足 100 ms 端到端 DDL；第二阶段还需要考虑更小 VLM、TensorRT/量化、更短生成上限或过载时的降级/准入。

{oracle_paragraph}

{semantic_paragraph}

## LSTM 训练信息

```json
{json.dumps(training_info, ensure_ascii=False, indent=2)}
```

## 结论边界

1. 这些结果只适用于本次硬件、BLIP 配置、FP 精度、batch size=1 和生成参数；换模型或硬件需要重新测量。
2. 当前为单进程稳态实验，GPU 负载变化有限。多 UE 阶段应采集真实并发/排队轨迹并加入 queue depth、在途任务剩余时间和 batch size。
3. 图片尺寸对固定 384×384 输入的 BLIP 主体计算量影响有限；它主要影响解码和预处理。内容特征能否显著改善结果，应以增强模型相对基础模型的测试结果为准，不能预设结论。
4. 当前图片生成后的 `output_tokens` 没有进入当前特征，避免了数据泄漏；只有过去已完成请求的 token 数进入历史序列。
"""
    (output_dir / "experiment_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input_csv).sort_values("request_id").reset_index(drop=True)
    if len(frame) < max(100, args.history + 30):
        print("Warning: fewer than 100 measured requests; results are only a smoke test.")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    enhanced = build_sequences(frame, args.history, ENHANCED_HISTORY, ENHANCED_CURRENT)
    basic = build_sequences(frame, args.history, BASIC_HISTORY, BASIC_CURRENT)
    oracle = build_sequences(frame, args.history, ENHANCED_HISTORY, ENHANCED_CURRENT + ["output_tokens"])
    split = chronological_split(len(enhanced.target))
    semantic: SequenceData | None = None
    semantic_info: dict[str, Any] | None = None
    if args.semantic_npz:
        semantic, semantic_info = add_semantic_features(
            frame,
            enhanced,
            split,
            args.semantic_npz,
            args.semantic_components,
        )
    train_idx, val_idx, test_idx = split
    actual_val = enhanced.target[val_idx]
    actual_test = enhanced.target[test_idx]
    metrics_rows: list[dict[str, Any]] = []
    prediction_columns: dict[str, np.ndarray] = {}
    upper_columns: dict[str, np.ndarray] = {}
    training_info: dict[str, Any] = {}

    # Causal baseline: only previously observed requests are used.
    rolling_all = np.asarray([frame.iloc[index - args.history : index]["latency_ms"].mean() for index in enhanced.target_indices])
    row, _, upper = evaluate_model("rolling_mean", actual_val, rolling_all[val_idx], actual_test, rolling_all[test_idx])
    row["deployable"] = True
    metrics_rows.append(row)
    prediction_columns["rolling_mean"] = rolling_all[test_idx]
    upper_columns["rolling_mean"] = upper

    tabular_models: list[tuple[str, SequenceData, str]] = [
        ("ridge_enhanced", enhanced, "ridge"),
        ("hist_gbr_enhanced", enhanced, "hist_gbr"),
    ]
    if semantic is not None:
        tabular_models.append(("ridge_semantic", semantic, "ridge"))
    for name, data, kind in tabular_models:
        estimator, val_pred, test_pred = fit_tabular(data, split, kind, args.seed)
        row, _, upper = evaluate_model(name, actual_val, val_pred, actual_test, test_pred)
        row["deployable"] = True
        metrics_rows.append(row)
        prediction_columns[name] = test_pred
        upper_columns[name] = upper
        if name == "hist_gbr_enhanced":
            importance = permutation_importance(
                estimator,
                data.tabular[test_idx],
                data.target[test_idx],
                scoring="neg_mean_absolute_error",
                n_repeats=15,
                random_state=args.seed,
            )
            pd.DataFrame(
                {
                    "feature": data.tabular_names,
                    "importance_mean": importance.importances_mean,
                    "importance_std": importance.importances_std,
                }
            ).sort_values("importance_mean", ascending=False).to_csv(output_dir / "feature_importance.csv", index=False)

    # Diagnostic upper bound only: current output_tokens is unknown before inference.
    _, oracle_val_pred, oracle_test_pred = fit_tabular(oracle, split, "ridge", args.seed)
    row, _, upper = evaluate_model(
        "oracle_current_tokens",
        actual_val,
        oracle_val_pred,
        actual_test,
        oracle_test_pred,
    )
    row["deployable"] = False
    metrics_rows.append(row)
    prediction_columns["oracle_current_tokens"] = oracle_test_pred
    upper_columns["oracle_current_tokens"] = upper

    lstm_models: list[tuple[str, SequenceData]] = [("lstm_basic", basic), ("lstm_enhanced", enhanced)]
    if semantic is not None:
        lstm_models.append(("lstm_semantic", semantic))
        training_info["semantic_features"] = semantic_info
        if args.semantic_cost_meta:
            training_info["semantic_cost_benchmark"] = json.loads(args.semantic_cost_meta.read_text(encoding="utf-8"))
    for name, data in lstm_models:
        val_pred, test_pred, info = train_lstm(
            data,
            split,
            device,
            args.epochs,
            args.batch_size,
            args.hidden_dim,
            args.patience,
            args.seed,
        )
        row, _, upper = evaluate_model(name, actual_val, val_pred, actual_test, test_pred)
        row["deployable"] = True
        metrics_rows.append(row)
        prediction_columns[name] = test_pred
        upper_columns[name] = upper
        training_info[name] = info

    metrics = pd.DataFrame(metrics_rows).sort_values("mae_ms").reset_index(drop=True)
    metrics.to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics.to_dict(orient="records"), ensure_ascii=False, indent=2), encoding="utf-8")

    request_ids = frame.iloc[enhanced.target_indices[test_idx]]["request_id"].to_numpy()
    predictions = pd.DataFrame({"request_id": request_ids, "actual_ms": actual_test})
    for name, values in prediction_columns.items():
        predictions[f"pred_{name}_ms"] = values
        predictions[f"upper95_{name}_ms"] = upper_columns[name]
        predictions[f"safe_air_budget_{name}_ms"] = np.maximum(0.0, 100.0 - upper_columns[name])
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    plot_results(predictions, metrics, output_dir)
    write_report(output_dir, args.input_csv.resolve(), frame, metrics, predictions, args.history, training_info)
    print(metrics.to_string(index=False))
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()

