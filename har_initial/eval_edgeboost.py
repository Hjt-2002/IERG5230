"""EdgeBoost-inspired confidence-calibrated Qwen/SmolVLM selective offload.

Calibration uses only labeled training clips. For each calibration frame,
the phone model's minimum generated-token probability is the available
on-device score. Two Platt calibrators estimate P(Smol correct | score) and
P(Qwen correct | score). A routing threshold is selected on a held-out
calibration subset to minimize measured compute while staying within 2 pp of
Qwen-only accuracy. The threshold is frozen before test replay.

Test replay uses the existing 1-fps UCF101 testlist01 and HMDB51 test split.
The learned router sends the current frame to Qwen. The fixed cascade uses
the same one-frame Qwen call for a matched comparison. The legacy 3-frame
hybrid is also reported from the original run for context.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import statistics
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import eval_stream
import policy
import vlm
from eval_video import (
    QWEN_TOKENS,
    SMOL_TOKENS,
    abs_path,
    append_jsonl,
    class_sentence,
    read_jsonl,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "eval_cooperation"
CAL_FRAMES = DATA / "calibration_frames"
PER_CLASS = 12
FIT_PER_CLASS = 8
SEED = 5230
LATENCY_TOLERANCE = 0.02
SIM_THRESHOLD = 0.70
PIXEL_SIDE = policy.PIXEL_SIDE


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _save_video_midpoint(video_bytes_writer, frame_path: Path) -> None:
    import cv2

    frame_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".avi", dir=DATA, delete=False) as tmp:
        temp_video = Path(tmp.name)
    try:
        video_bytes_writer(temp_video)
        capture = cv2.VideoCapture(str(temp_video))
        if not capture.isOpened():
            raise RuntimeError(f"cannot decode {temp_video.name}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if count > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, count // 2)
        ok, frame = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError("no decodable video frame")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(frame_path, format="JPEG", quality=90)
    finally:
        temp_video.unlink(missing_ok=True)


def _choose_ucf() -> list[dict]:
    split_dir = DATA / "ucf101" / "splits" / "ucfTrainTestlist"
    class_rows = (split_dir / "classInd.txt").read_text(encoding="utf-8").splitlines()
    class_by_index = {int(line.split()[0]): line.split()[1] for line in class_rows if line.strip()}
    grouped: dict[str, list[str]] = {}
    for line in (split_dir / "trainlist01.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 2:
            grouped.setdefault(fields[0].split("/", 1)[0], []).append(fields[0])
    rng = random.Random(SEED)
    chosen = []
    for label in sorted(grouped):
        entries = grouped[label][:]
        rng.shuffle(entries)
        if len(entries) < PER_CLASS:
            raise RuntimeError(f"too few UCF training clips for {label}")
        for order, source in enumerate(entries[:PER_CLASS]):
            chosen.append({"label": label, "source": source, "fit": order < FIT_PER_CLASS})
    return chosen


def _choose_hmdb() -> list[dict]:
    import csv as csv_module

    metadata = DATA / "hmdb51" / "metadata_train.csv"
    rows = list(csv_module.DictReader(metadata.open(encoding="utf-8", newline="")))
    grouped: dict[str, list[str]] = {}
    for row in rows:
        source = row.get("file_name") or row.get("filename")
        if source:
            grouped.setdefault(row["label"], []).append(source)
    rng = random.Random(SEED)
    chosen = []
    for label in sorted(grouped):
        entries = grouped[label][:]
        rng.shuffle(entries)
        if len(entries) < PER_CLASS:
            raise RuntimeError(f"too few HMDB training clips for {label}")
        for order, source in enumerate(entries[:PER_CLASS]):
            chosen.append({"label": label, "source": source, "fit": order < FIT_PER_CLASS})
    return chosen


def _manifest_path(dataset: str) -> Path:
    return OUT / "calibration" / dataset / "samples.json"


def prepare_ucf() -> list[dict]:
    chosen = _choose_ucf()
    manifest = _manifest_path("ucf101")
    stored = {row["source"]: row for row in json.loads(manifest.read_text(encoding="utf-8"))} if manifest.exists() else {}
    archive_path = DATA / "ucf101" / "UCF101.zip"
    if not archive_path.exists():
        raise FileNotFoundError(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
        for number, row in enumerate(chosen, 1):
            source = row["source"]
            identity = _sha("ucf:" + source)
            image_path = CAL_FRAMES / "ucf101" / f"{identity}.jpg"
            if not image_path.exists():
                candidates = [f"UCF-101/{source}", source]
                member = next((item for item in candidates if item in names), None)
                if member is None:
                    raise RuntimeError(f"UCF video missing from archive: {source}")
                def write_video(path: Path, member: str = member) -> None:
                    with archive.open(member) as src, path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                _save_video_midpoint(write_video, image_path)
            stored[source] = {**row, "id": identity, "image": str(image_path.relative_to(ROOT))}
            if number % 100 == 0 or number == len(chosen):
                print(f"ucf101 calibration frames {number}/{len(chosen)}", flush=True)
    result = [stored[row["source"]] for row in chosen]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def prepare_hmdb() -> list[dict]:
    from huggingface_hub import hf_hub_download
    import tarfile

    chosen = _choose_hmdb()
    manifest = _manifest_path("hmdb51")
    stored = {row["source"]: row for row in json.loads(manifest.read_text(encoding="utf-8"))} if manifest.exists() else {}
    # The dataset metadata CSV stores ``videos/<class>/<filename>`` while
    # the WebDataset tar sidecars store the basename and class separately.
    selected = {(row["label"], Path(row["source"]).name): row for row in chosen}
    for shard_index in range(3):
        shard_name = f"shards/train-{shard_index:06d}.tar"
        shard_path = Path(hf_hub_download(
            repo_id="Sina272/hmdb51-v4",
            filename=shard_name,
            repo_type="dataset",
            local_dir=str(DATA / "hmdb51"),
        ))
        print(f"hmdb51 scanning {shard_name}", flush=True)
        with tarfile.open(shard_path, "r:") as archive:
            members = archive.getmembers()
            by_name = {member.name: member for member in members}
            for member in members:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                try:
                    meta = json.loads(stream.read().decode("utf-8"))
                except Exception:
                    continue
                source = meta.get("filename")
                row = selected.get((meta.get("label"), source))
                if row is None or row["source"] in stored:
                    continue
                avi_name = member.name[:-5] + ".avi"
                avi_member = by_name.get(avi_name)
                if avi_member is None:
                    continue
                image_path = CAL_FRAMES / "hmdb51" / f"{_sha('hmdb:' + source)}.jpg"
                if not image_path.exists():
                    def write_video(path: Path, avi_member=avi_member) -> None:
                        src = archive.extractfile(avi_member)
                        if src is None:
                            raise RuntimeError(f"missing {avi_member.name}")
                        with src, path.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    _save_video_midpoint(write_video, image_path)
                stored[row["source"]] = {**row, "id": _sha("hmdb:" + row["source"]), "image": str(image_path.relative_to(ROOT))}
                if len(stored) % 100 == 0:
                    print(f"hmdb51 calibration frames {len(stored)}/{len(chosen)}", flush=True)
    missing = [row["source"] for row in chosen if row["source"] not in stored]
    if missing:
        raise RuntimeError(f"HMDB calibration videos missing from shards: {missing[:4]} ({len(missing)} total)")
    result = [stored[row["source"]] for row in chosen]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_or_prepare(dataset: str) -> list[dict]:
    manifest = _manifest_path(dataset)
    if manifest.exists():
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        if len(rows) == PER_CLASS * (101 if dataset == "ucf101" else 51) and all(abs_path(row["image"]).exists() for row in rows):
            return rows
    return prepare_ucf() if dataset == "ucf101" else prepare_hmdb()


def read_cache(path: Path) -> dict[str, dict]:
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("error") and row.get("compute_ms") is not None:
                    rows[row["id"]] = row
    return rows


def infer_calibration(dataset: str, samples: list[dict], kind: str) -> None:
    path = OUT / "calibration" / dataset / f"{kind}.jsonl"
    done = read_cache(path)
    pending = [row for row in samples if row["id"] not in done]
    if not pending:
        print(f"{dataset} {kind} calibration cache has {len(done)}", flush=True)
        return
    device = vlm.pick_device()
    print(f"{dataset} {kind} calibration inference {len(pending)} on {device}", flush=True)
    model, processor = vlm.load_smolvlm(device) if kind == "smol" else vlm.load_qwen(device)
    try:
        warm_image = Image.open(abs_path(pending[0]["image"])).convert("RGB")
        try:
            vlm.generate(kind, model, processor, warm_image, vlm.SMOL_PROMPT, SMOL_TOKENS if kind == "smol" else QWEN_TOKENS)
        finally:
            warm_image.close()
        start = time.perf_counter()
        for number, row in enumerate(pending, 1):
            image = Image.open(abs_path(row["image"])).convert("RGB")
            try:
                generated = vlm.generate(kind, model, processor, image, vlm.SMOL_PROMPT, SMOL_TOKENS if kind == "smol" else QWEN_TOKENS)
            except Exception as exc:  # noqa: BLE001
                append_jsonl(path, {"id": row["id"], "error": str(exc)})
                continue
            finally:
                image.close()
            result = {
                "id": row["id"],
                "source": row["source"],
                "label": row["label"],
                "fit": row["fit"],
                "raw": generated["raw"],
                "confidence": generated["confidence"],
                "compute_ms": generated["compute_ms"],
            }
            append_jsonl(path, result)
            if number == 1 or number % 50 == 0 or number == len(pending):
                elapsed = time.perf_counter() - start
                print(f"{dataset} {kind} {number}/{len(pending)} {result['compute_ms']} ms", flush=True)
    finally:
        del model, processor
        try:
            import torch
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _class_options(dataset: str, labels: list[str]) -> list[dict]:
    return [{"id": name, "en": class_sentence(name), "zh": ""} for name in labels]


def _score_phrases(phrases: list[str], options: list[dict], batch_size: int = 128) -> dict[str, dict]:
    """BGE cosine class scores for each unique phrase, batched for speed."""
    unique = list(dict.fromkeys(vlm.canon(text) for text in phrases if vlm.canon(text)))
    labels = [item["id"] for item in options]
    bank = vlm._option_matrix(options)
    out: dict[str, dict] = {}
    for start in range(0, len(unique), batch_size):
        chunk = unique[start : start + batch_size]
        vectors = vlm._encode_phrases(chunk)
        sims = vectors @ bank.T
        for offset, text in enumerate(chunk):
            order = torch_argsort(sims[offset])
            top = int(order[0])
            second = int(order[1]) if len(order) > 1 else top
            out[text] = {
                "pred": labels[top],
                "top": float(sims[offset, top]),
                "second": float(sims[offset, second]),
                "margin": float(sims[offset, top] - sims[offset, second]),
                "scores": [float(value) for value in sims[offset]],
            }
    return out


def _measure_semantic_gate_ms(phrases: list[str], options: list[dict], limit: int = 100) -> dict:
    """Measure one uncached BGE phrase-to-class margin calculation per caption."""
    unique = list(dict.fromkeys(vlm.canon(text) for text in phrases if vlm.canon(text)))[:limit]
    if not unique:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "samples": 0}
    bank = vlm._option_matrix(options)
    # Warm the tokenizer and encoder before recording per-caption latency.
    _ = (vlm._encode_phrases([unique[0]]) @ bank.T).detach().cpu().numpy()
    elapsed = []
    for text in unique:
        start = time.perf_counter()
        similarities = (vlm._encode_phrases([text]) @ bank.T).detach().cpu().numpy()[0]
        _ = np.partition(similarities, -2)[-2:]
        elapsed.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": float(statistics.mean(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95, method="linear")),
        "samples": len(elapsed),
    }


def torch_argsort(row):
    return row.argsort(descending=True).tolist()


def _logit(p: float) -> float:
    clipped = min(max(float(p), 1e-5), 1.0 - 1e-5)
    return math.log(clipped / (1.0 - clipped))


def fit_platt(confidence: list[float], correct: list[int]) -> dict:
    """Fit logistic correctness calibration from the scalar SmolVLM score."""
    x = np.asarray([_logit(float(value)) for value in confidence], dtype=np.float64)
    mean = float(x.mean())
    scale = float(x.std()) or 1.0
    z = (x - mean) / scale
    design = np.column_stack([np.ones_like(z), z])
    y = np.asarray(correct, dtype=np.float64)
    beta = np.zeros(2, dtype=np.float64)
    penalty = np.diag([0.0, 1e-2])
    for _ in range(80):
        pred = 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -30, 30)))
        grad = design.T @ (pred - y) + penalty @ beta
        weights = np.maximum(pred * (1.0 - pred), 1e-6)
        hessian = (design.T * weights) @ design + penalty + np.eye(2) * 1e-8
        step = np.linalg.solve(hessian, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return {"mean": mean, "scale": scale, "beta": beta.tolist(), "n": len(y), "positive_rate": float(y.mean())}


def predict_platt(model: dict, confidence: float) -> float:
    z = (_logit(float(confidence)) - model["mean"]) / model["scale"]
    a, b = model["beta"]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a + b * z))))


def fit_logistic_features(features: list[list[float]], correct: list[int]) -> dict:
    """Regularized logistic calibration for confidence plus semantic-margin features."""
    x = np.asarray(features, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(z)), z])
    y = np.asarray(correct, dtype=np.float64)
    beta = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.diag([0.0] + [1.0] * (design.shape[1] - 1))
    for _ in range(100):
        pred = 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -30, 30)))
        grad = design.T @ (pred - y) + penalty @ beta
        weights = np.maximum(pred * (1.0 - pred), 1e-6)
        hessian = (design.T * weights) @ design + penalty + np.eye(design.shape[1]) * 1e-8
        step = np.linalg.solve(hessian, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return {
        "mean": mean.tolist(), "scale": scale.tolist(), "beta": beta.tolist(),
        "n": len(y), "positive_rate": float(y.mean()), "feature_type": "semantic_margin",
    }


def predict_logistic_features(model: dict, features: list[float]) -> float:
    x = np.asarray(features, dtype=np.float64)
    z = (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
    logits = float(model["beta"][0] + np.dot(np.asarray(model["beta"][1:]), z))
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logits))))


def predict_reliability(model: dict, confidence: float, semantic_features: list[float] | None = None) -> float:
    if model.get("feature_type") == "semantic_margin":
        return predict_logistic_features(model, [_logit(confidence), *(semantic_features or [0.0, 0.0])])
    return predict_platt(model, confidence)


def _calibration_probability(model: dict, row: dict) -> float:
    return predict_reliability(model, row["confidence"], row.get("semantic_features"))


def _choose_delta_threshold(cal_s: dict, cal_q: dict, validation: list[dict]) -> dict:
    candidates = sorted({-1.0, 1.0, *[
        _calibration_probability(cal_q, row) - _calibration_probability(cal_s, row)
        for row in validation
    ]})
    # The accuracy floor and routed outcome use raw Qwen predictions. This is
    # selective offloading, where the server answer replaces the edge answer.
    qwen_acc = sum(row.get("qwen_raw_correct", row["qwen_correct"]) for row in validation) / len(validation)
    allowed = qwen_acc - LATENCY_TOLERANCE
    evaluated = []
    for threshold in candidates:
        routes = [
            _calibration_probability(cal_q, row) - _calibration_probability(cal_s, row) >= threshold
            for row in validation
        ]
        correct = sum((row["qwen_correct"] if route else row["smol_correct"]) for row, route in zip(validation, routes))
        accuracy = correct / len(validation)
        latency = sum(
            (row["smol_ms"] + (row.get("semantic_gate_ms", 0.0) if cal_s.get("feature_type") == "semantic_margin" else 0.0))
            + ((row["qwen_ms"] + row.get("qwen_tail_ms", 0.0)) if route else 0.0)
            for row, route in zip(validation, routes)
        ) / len(validation)
        route_rate = sum(routes) / len(routes)
        evaluated.append({"threshold": threshold, "accuracy": accuracy, "mean_latency_ms": latency, "route_rate": route_rate})
    feasible = [row for row in evaluated if row["accuracy"] >= allowed]
    if feasible:
        chosen = min(feasible, key=lambda row: (row["mean_latency_ms"], -row["accuracy"]))
    else:
        chosen = max(evaluated, key=lambda row: (row["accuracy"], -row["mean_latency_ms"]))
    return {
        "target": f"Minimize compute on calibration holdout subject to accuracy >= Qwen - {LATENCY_TOLERANCE:.0%}",
        "qwen_accuracy": qwen_acc,
        "accuracy_floor": allowed,
        "feasible_threshold_found": bool(feasible),
        "chosen": chosen,
        "all_thresholds": evaluated,
    }


def _make_similarity():
    cache: dict[tuple[str, str], tuple[float, float]] = {}
    def compare(left: str, right: str) -> tuple[float, float]:
        a, b = vlm.canon(left), vlm.canon(right)
        if not a or not b:
            return 0.0, 0.0
        key = tuple(sorted((a, b)))
        if key not in cache:
            start = time.perf_counter()
            value = vlm.phrase_similarity(left, right)
            cache[key] = (value, (time.perf_counter() - start) * 1000.0)
        return cache[key]
    return compare


def walk_calibrated(frames: list[dict], qwen_by_frame: list[dict], smol_cal: dict, qwen_cal: dict,
                    threshold: float, similarity, accept_qwen: bool = True,
                    fixed_confidence_threshold: float | None = None,
                    semantic_stats_by_phrase: dict[str, dict] | None = None,
                    semantic_gate_ms: float = 0.0) -> dict:
    segment = ""
    leave = 0
    previous_pixels = None
    steps: list[tuple] = []
    uploads = skips = smol_calls = 0
    for index, frame in enumerate(frames):
        steps.append(("local", float(frame["pixel_ms"])))
        pixels = frame["pixels"]
        if segment and leave == 0 and previous_pixels is not None and policy.pixel_mad(previous_pixels, pixels) < policy.PIXEL_MAD_MAX:
            previous_pixels = pixels
            skips += 1
            continue
        previous_pixels = pixels
        steps.append(("local", float(frame["smol_ms"])))
        smol_calls += 1
        sentence = policy.clean_phrase(frame.get("smol_raw") or "")
        confidence = float(frame.get("smol_confidence") or 0.0)
        semantic_features = None
        if semantic_stats_by_phrase is not None:
            semantic_item = semantic_stats_by_phrase.get(vlm.canon(sentence), {})
            semantic_features = [float(semantic_item.get("top", 0.0)), float(semantic_item.get("margin", 0.0))]
            if sentence:
                steps.append(("local", float(semantic_gate_ms)))
        if fixed_confidence_threshold is None:
            delta = (
                predict_reliability(qwen_cal, confidence, semantic_features)
                - predict_reliability(smol_cal, confidence, semantic_features)
            )
            route = delta >= threshold
        else:
            route = confidence < fixed_confidence_threshold
        if segment:
            sim_score, sim_ms = similarity(sentence, segment)
            steps.append(("cpu", sim_ms))
            if sim_score >= SIM_THRESHOLD:
                leave = 0
                # Honor a calibrated route even within the same segment only when it predicts Qwen benefit.
            else:
                leave += 1
                if leave < policy.LEAVE_LIMIT and not route:
                    continue
                if leave >= policy.LEAVE_LIMIT:
                    route = True
        elif not sentence:
            route = True

        if not route:
            if not segment and sentence:
                segment = sentence
            elif segment and sentence and leave >= policy.LEAVE_LIMIT:
                segment = sentence
                leave = 0
            continue

        qrow = qwen_by_frame[index]
        qwen_phrase = policy.clean_phrase(qrow.get("raw") or "")
        if accept_qwen:
            steps.append(("gpu", float(qrow.get("compute_ms") or 0.0), 0.0))
            segment = qwen_phrase or sentence or segment
        else:
            agree_phone, elapsed = similarity(sentence, qwen_phrase) if sentence or qwen_phrase else (0.0, 0.0)
            tail = elapsed
            agree_previous = 0.0
            if segment and qwen_phrase:
                agree_previous, elapsed = similarity(segment, qwen_phrase)
                tail += elapsed
            steps.append(("gpu", float(qrow.get("compute_ms") or 0.0), tail))
            decision = policy.outcome_qwen(sentence, segment, qwen_phrase, agree_phone, agree_previous, SIM_THRESHOLD, 1)
            segment = decision["final"]
        leave = 0
        uploads += 1
    total = 0.0
    for step in steps:
        total += step[1] + (step[2] if len(step) > 2 else 0.0)
    return {"phrase": segment, "latency_ms": round(total, 1), "uploads": uploads, "skips": skips,
            "smol_calls": smol_calls, "frames": len(frames), "frames_sent": uploads, "steps": steps}


def _class_pred(phrase: str, scores: dict[str, dict]) -> str | None:
    item = scores.get(vlm.canon(phrase))
    return item.get("pred") if item else None


def _metrics(rows: list[dict], labels: list[str]) -> dict:
    total = len(rows)
    correct = sum(row["pred"] == row["label"] for row in rows)
    latencies = np.asarray([float(row["latency_ms"]) for row in rows])
    uploads = [int(row["uploads"]) for row in rows]
    frames_sent = [int(row.get("frames_sent", row["uploads"])) for row in rows]
    sampled_frames = sum(int(row["frames"]) for row in rows)
    per_class = []
    for label in labels:
        subset = [row for row in rows if row["label"] == label]
        if subset:
            per_class.append(sum(row["pred"] == label for row in subset) / len(subset))
    return {
        "correct": int(correct), "total": total, "accuracy": correct / total if total else 0.0,
        "macro_accuracy": statistics.mean(per_class) if per_class else 0.0,
        "mean_latency_ms": float(latencies.mean()) if total else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95, method="linear")) if total else 0.0,
        "mean_latency_ms_per_sampled_frame": float(latencies.sum() / sampled_frames) if sampled_frames else 0.0,
        "mean_qwen_calls_per_clip": statistics.mean(uploads) if total else 0.0,
        "qwen_call_rate_per_frame": sum(uploads) / sampled_frames if sampled_frames else 0.0,
        "mean_qwen_images_sent_per_clip": statistics.mean(frames_sent) if total else 0.0,
        "qwen_image_rate_per_frame": sum(frames_sent) / sampled_frames if sampled_frames else 0.0,
    }


def _bootstrap_delta(rows: list[dict], baseline_key: str, candidate_key: str, iterations: int = 3000) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(rows)
    baseline = np.asarray([rows[i][baseline_key] for i in range(n)], dtype=np.float64)
    candidate = np.asarray([rows[i][candidate_key] for i in range(n)], dtype=np.float64)
    delta = candidate - baseline
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["label"], []).append(i)
    samples = np.empty(iterations, dtype=np.float64)
    for i in range(iterations):
        chosen = np.concatenate([rng.choice(indices, size=len(indices), replace=True) for indices in groups.values()])
        samples[i] = delta[chosen].mean()
    return {
        "mean_accuracy_delta": float(delta.mean()),
        "ci95": [float(x) for x in np.quantile(samples, [0.025, 0.975])],
        "n_bootstrap": iterations,
        "method": "paired clip bootstrap, stratified by ground-truth class",
    }


def _legacy_hybrid_metrics(dataset: str) -> dict:
    """Pull the previously run 1-fps, three-frame-buffer hybrid for context."""
    path = ROOT / "eval_video_results_1fps" / "summary.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    branch = report["datasets"][dataset]["hybrid"]
    return {
        "correct": int(branch["correct"]),
        "total": int(branch["total"]),
        "accuracy": float(branch["accuracy"]),
        "mean_latency_ms": float(branch["mean_latency_ms"]),
        "p95_latency_ms": float(branch["p95_latency_ms"]),
        "mean_qwen_calls_per_clip": float(branch["mean_uploads"]),
        "qwen_call_rate_per_frame": float(branch["call_rate"]),
        "mean_frames_sent_per_clip": float(branch["mean_frames_sent"]),
        "protocol": "previous 1-fps hybrid with a 3-frame Qwen ring buffer",
    }


def _load_test(dataset: str) -> tuple[list[dict], list[tuple[dict, list[dict]]], dict, dict, list[str]]:
    from eval_stream import load_prepared, read_windows

    # Use the full 1-fps manifest. eval_stream._source_clips points at the
    # older three-frame manifest, which would silently truncate each clip.
    manifest = ROOT / "eval_video_results_1fps" / dataset / "clips.json"
    clips = json.loads(manifest.read_text(encoding="utf-8"))
    if not clips:
        raise RuntimeError(f"{manifest} has no clips")
    smol_cache = read_jsonl(ROOT / "eval_video_results_1fps" / dataset / "smol.jsonl")
    windows = read_windows(ROOT / "eval_video_results_1fps" / dataset / "qwen_window.jsonl")
    prepared = load_prepared(clips, smol_cache)
    labels = sorted({clip["label"] for clip in clips})
    qwen_by_clip: dict[str, list[dict]] = {}
    for clip in clips:
        entries = []
        for index in range(len(clip["frames"])):
            row = windows.get((clip["id"], index, index))
            if row is None:
                raise RuntimeError(f"missing cached single-frame Qwen output {dataset} {clip['id']} #{index}")
            entries.append(row)
        qwen_by_clip[clip["id"]] = entries
    phrases = []
    for _, frames in prepared:
        phrases.extend(frame.get("smol_raw") or "" for frame in frames)
    for entries in qwen_by_clip.values():
        phrases.extend(row.get("raw") or "" for row in entries)
    return clips, prepared, qwen_by_clip, {"phrases": phrases}, labels


def evaluate_dataset(dataset: str, samples: list[dict]) -> dict:
    smol_cal = read_cache(OUT / "calibration" / dataset / "smol.jsonl")
    qwen_cal = read_cache(OUT / "calibration" / dataset / "qwen.jsonl")
    labels = sorted({row["label"] for row in samples})
    options = _class_options(dataset, labels)
    test_clips, prepared, qwen_by_clip, phrase_payload, test_labels = _load_test(dataset)
    all_phrases = phrase_payload["phrases"] + [row.get("raw") or "" for row in smol_cal.values()] + [row.get("raw") or "" for row in qwen_cal.values()]
    scores = _score_phrases(all_phrases, options)
    semantic_gate_latency = _measure_semantic_gate_ms(phrase_payload["phrases"], options)
    print(
        f"{dataset} BGE margin gate latency {semantic_gate_latency['mean_ms']:.2f} ms "
        f"(p95 {semantic_gate_latency['p95_ms']:.2f} ms, n={semantic_gate_latency['samples']})",
        flush=True,
    )
    sim = _make_similarity()

    fit_rows, val_rows = [], []
    for sample in samples:
        srow, qrow = smol_cal.get(sample["id"]), qwen_cal.get(sample["id"])
        if srow is None or qrow is None:
            raise RuntimeError(f"missing calibration outputs {dataset} {sample['id']}")
        fit = bool(sample["fit"])
        target = fit_rows if fit else val_rows
        smol_phrase = policy.clean_phrase(srow.get("raw") or "")
        qwen_phrase = policy.clean_phrase(qrow.get("raw") or "")
        semantic_score = scores.get(vlm.canon(smol_phrase), {})
        target.append({
            **sample,
            "confidence": float(srow.get("confidence") or 0.0),
            "semantic_features": [float(semantic_score.get("top", 0.0)), float(semantic_score.get("margin", 0.0))],
            "semantic_gate_ms": semantic_gate_latency["mean_ms"] if smol_phrase else 0.0,
            "smol_correct": int(_class_pred(smol_phrase, scores) == sample["label"]),
            "qwen_correct": int(_class_pred(qwen_phrase, scores) == sample["label"]),
            "qwen_raw_correct": int(_class_pred(qwen_phrase, scores) == sample["label"]),
            "smol_ms": float(srow.get("compute_ms") or 0.0),
            "qwen_ms": float(qrow.get("compute_ms") or 0.0),
        })
    smol_calibrator = fit_platt([r["confidence"] for r in fit_rows], [r["smol_correct"] for r in fit_rows])
    qwen_calibrator = fit_platt([r["confidence"] for r in fit_rows], [r["qwen_correct"] for r in fit_rows])
    selection = _choose_delta_threshold(smol_calibrator, qwen_calibrator, val_rows)
    threshold = float(selection["chosen"]["threshold"])
    margin_smol_calibrator = fit_logistic_features(
        [[_logit(r["confidence"]), *r["semantic_features"]] for r in fit_rows],
        [r["smol_correct"] for r in fit_rows],
    )
    margin_qwen_calibrator = fit_logistic_features(
        [[_logit(r["confidence"]), *r["semantic_features"]] for r in fit_rows],
        [r["qwen_correct"] for r in fit_rows],
    )
    margin_selection = _choose_delta_threshold(margin_smol_calibrator, margin_qwen_calibrator, val_rows)
    margin_threshold = float(margin_selection["chosen"]["threshold"])
    sweep_path = OUT / f"{dataset}_threshold_sensitivity.csv"
    with sweep_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["threshold", "accuracy", "mean_latency_ms", "qwen_call_rate", "meets_accuracy_floor", "selected"])
        writer.writeheader()
        for candidate in selection["all_thresholds"]:
            writer.writerow({
                "threshold": candidate["threshold"],
                "accuracy": candidate["accuracy"],
                "mean_latency_ms": candidate["mean_latency_ms"],
                "qwen_call_rate": candidate["route_rate"],
                "meets_accuracy_floor": candidate["accuracy"] >= selection["accuracy_floor"],
                "selected": candidate["threshold"] == threshold,
            })
    margin_sweep_path = OUT / f"{dataset}_semantic_margin_threshold_sensitivity.csv"
    with margin_sweep_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["threshold", "accuracy", "mean_latency_ms", "qwen_call_rate", "meets_accuracy_floor", "selected"])
        writer.writeheader()
        for candidate in margin_selection["all_thresholds"]:
            writer.writerow({
                "threshold": candidate["threshold"],
                "accuracy": candidate["accuracy"],
                "mean_latency_ms": candidate["mean_latency_ms"],
                "qwen_call_rate": candidate["route_rate"],
                "meets_accuracy_floor": candidate["accuracy"] >= margin_selection["accuracy_floor"],
                "selected": candidate["threshold"] == margin_threshold,
            })

    # Calibration holdout diagnostics.
    val_brier = lambda model, key: statistics.mean((_calibration_probability(model, row) - row[key]) ** 2 for row in val_rows)

    test_scores: list[dict] = []
    fixed_scores: list[dict] = []
    fixed_direct_scores: list[dict] = []
    arbitration_scores: list[dict] = []
    margin_scores: list[dict] = []
    smol_scores: list[dict] = []
    qwen_scores: list[dict] = []
    per_clip: list[dict] = []
    for clip_index, (clip, frames) in enumerate(prepared, 1):
        qframes = qwen_by_clip[clip["id"]]
        qwen_single = lambda start, end, rows=qframes: {"raw": rows[end].get("raw") or "", "ms": float(rows[end].get("compute_ms") or 0.0)}
        # Existing fixed confidence rule, matched to a one-frame server call.
        fixed = eval_stream.walk_live(frames, "hybrid", policy.CONFIDENCE_DEFAULT, SIM_THRESHOLD, qwen_single, sim)
        # This callback submits only the current image even though walk_live
        # also records the size of its general-purpose ring-buffer window.
        fixed["frames_sent"] = fixed["uploads"]
        fixed_pred = _class_pred(fixed["phrase"], scores)
        fixed_scores.append({"clip": clip, "result": fixed, "pred": fixed_pred})
        fixed_direct = walk_calibrated(
            frames, qframes, smol_calibrator, qwen_calibrator, threshold, sim,
            accept_qwen=True, fixed_confidence_threshold=policy.CONFIDENCE_DEFAULT,
        )
        fixed_direct_scores.append({"clip": clip, "result": fixed_direct, "pred": _class_pred(fixed_direct["phrase"], scores)})
        # The calibrated cascade accepts Qwen's answer whenever it offloads.
        advanced = walk_calibrated(frames, qframes, smol_calibrator, qwen_calibrator, threshold, sim, accept_qwen=True)
        advanced_pred = _class_pred(advanced["phrase"], scores)
        test_scores.append({"clip": clip, "result": advanced, "pred": advanced_pred})
        margin_advanced = walk_calibrated(
            frames, qframes, margin_smol_calibrator, margin_qwen_calibrator,
            margin_threshold, sim, accept_qwen=True,
            semantic_stats_by_phrase=scores,
            semantic_gate_ms=semantic_gate_latency["mean_ms"],
        )
        margin_scores.append({"clip": clip, "result": margin_advanced, "pred": _class_pred(margin_advanced["phrase"], scores)})
        # Ablation with the project's existing semantic arbitration after offload.
        arbitration = walk_calibrated(frames, qframes, smol_calibrator, qwen_calibrator, threshold, sim, accept_qwen=False)
        arbitration_scores.append({"clip": clip, "result": arbitration, "pred": _class_pred(arbitration["phrase"], scores)})
        smol = eval_stream.walk_live(frames, "smol", 0.5, SIM_THRESHOLD, qwen_single, sim)
        smol_scores.append({"clip": clip, "result": smol, "pred": _class_pred(smol["phrase"], scores)})
        qwen_result = eval_stream.walk_qwen(qframes)
        qwen_scores.append({"clip": clip, "result": qwen_result, "pred": _class_pred(qwen_result["phrase"], scores)})
        if clip_index % 500 == 0 or clip_index == len(prepared):
            print(f"{dataset} clip replay {clip_index}/{len(prepared)}", flush=True)

    def as_rows(items):
        return [{
            "label": item["clip"]["label"], "pred": item["pred"],
            "latency_ms": item["result"]["latency_ms"],
            "uploads": item["result"]["uploads"],
            "frames_sent": item["result"].get("frames_sent", item["result"]["uploads"]),
            "frames": item["result"]["frames"],
        } for item in items]

    # Paired accuracy bootstrap for the adaptive policy versus both matched baselines.
    acc_pairs = []
    for idx in range(len(test_clips)):
        acc_pairs.append({
            "label": test_clips[idx]["label"],
            "smol": int(smol_scores[idx]["pred"] == test_clips[idx]["label"]),
            "qwen": int(qwen_scores[idx]["pred"] == test_clips[idx]["label"]),
            "fixed": int(fixed_scores[idx]["pred"] == test_clips[idx]["label"]),
            "fixed_direct": int(fixed_direct_scores[idx]["pred"] == test_clips[idx]["label"]),
            "adaptive": int(test_scores[idx]["pred"] == test_clips[idx]["label"]),
            "margin_adaptive": int(margin_scores[idx]["pred"] == test_clips[idx]["label"]),
            "arbitration": int(arbitration_scores[idx]["pred"] == test_clips[idx]["label"]),
        })
    summary = {
        "calibration": {
            "source": "UCF101 trainlist01 / HMDB51 metadata_train; no test clips used for fitting or threshold selection",
            "sampled_clips": len(samples), "fit_clips": len(fit_rows), "selection_clips": len(val_rows),
            "sample_design": f"{PER_CLASS} midpoint frames per class; {FIT_PER_CLASS} fit and {PER_CLASS - FIT_PER_CLASS} threshold-selection clips per class; seed={SEED}",
            "threshold_selection_unit": "one held-out midpoint frame per training clip",
            "threshold_selection_metric": "frame-level semantic class accuracy, with selective offload required to stay within 2 percentage points of raw Qwen-only",
            "fit_smol_correct_rate": smol_calibrator["positive_rate"],
            "fit_qwen_correct_rate": qwen_calibrator["positive_rate"],
            "smol_correctness_platt": smol_calibrator,
            "qwen_correctness_platt": qwen_calibrator,
            "selection_rule": selection,
            "semantic_margin_calibration": {
                "features": ["SmolVLM minimum-token logit", "BGE top class cosine", "BGE top-two cosine margin"],
                "smol_correctness_logistic": margin_smol_calibrator,
                "qwen_correctness_logistic": margin_qwen_calibrator,
                "selection_rule": margin_selection,
                "gate_latency": semantic_gate_latency,
            },
            "selection_holdout": {
                "smol_brier": val_brier(smol_calibrator, "smol_correct"),
                "qwen_brier": val_brier(qwen_calibrator, "qwen_correct"),
                "smol_semantic_margin_brier": val_brier(margin_smol_calibrator, "smol_correct"),
                "qwen_semantic_margin_brier": val_brier(margin_qwen_calibrator, "qwen_correct"),
                "smol_accuracy": statistics.mean(row["smol_correct"] for row in val_rows),
                "qwen_accuracy": statistics.mean(row["qwen_raw_correct"] for row in val_rows),
                "adaptive_accuracy": selection["chosen"]["accuracy"],
            },
        },
        "test_protocol": {
            "models": {"edge": vlm.SMOL_ID, "server": vlm.QWEN_ID},
            "dataset_split": "UCF101 official split 1 testlist01; HMDB51 metadata_test split",
            "sampling": "all available integer-second frames from each trimmed test clip",
            "state": "reset at each clip boundary",
            "qwen_input": "one current frame per adaptive/fixed escalation; Qwen-only sends every sampled frame separately",
            "qwen_acceptance": "direct selective-offload branches accept Qwen's phrase; a separate ablation uses the project's semantic arbitration",
            "semantic_margin_gate": "BGE top class cosine and top-two cosine margin, with measured per-caption gate latency",
            "pixel_skip": "same 32x32 grayscale MAD < 10 rule for Smol/hybrid/adaptive branches",
            "matcher": "BAAI/bge-small-en-v1.5 cosine to dataset class sentences",
            "threshold_selected_on_test": False,
            "latency": "measured laptop compute only, including frame pixel check, SmolVLM, Qwen if called, and phrase comparisons; excludes 1-second capture wait and network RTT",
            "calibration_limit": "threshold selection uses isolated midpoint frames; the frozen policy is evaluated with temporal clip state on the full test sequences",
        },
        "branches": {
            "smol_only": _metrics(as_rows(smol_scores), test_labels),
            "qwen_each_frame": _metrics(as_rows(qwen_scores), test_labels),
            "fixed_confidence_matched_single_frame": _metrics(as_rows(fixed_scores), test_labels),
            "fixed_confidence_direct_qwen": _metrics(as_rows(fixed_direct_scores), test_labels),
            "edgeboost_inspired_calibrated_selective_offload": _metrics(as_rows(test_scores), test_labels),
            "semantic_margin_calibrated_selective_offload": _metrics(as_rows(margin_scores), test_labels),
            "calibrated_route_with_existing_semantic_arbitration": _metrics(as_rows(arbitration_scores), test_labels),
            "legacy_three_frame_hybrid_context": _legacy_hybrid_metrics(dataset),
        },
        "paired_accuracy_bootstrap": {
            "adaptive_vs_fixed_policy": _bootstrap_delta(acc_pairs, "fixed", "adaptive"),
            "adaptive_vs_fixed_direct_qwen": _bootstrap_delta(acc_pairs, "fixed_direct", "adaptive"),
            "semantic_margin_vs_confidence_router": _bootstrap_delta(acc_pairs, "adaptive", "margin_adaptive"),
            "semantic_margin_vs_fixed_direct_qwen": _bootstrap_delta(acc_pairs, "fixed_direct", "margin_adaptive"),
            "semantic_margin_vs_qwen": _bootstrap_delta(acc_pairs, "qwen", "margin_adaptive"),
            "adaptive_vs_existing_arbitration": _bootstrap_delta(acc_pairs, "arbitration", "adaptive"),
            "adaptive_vs_smol": _bootstrap_delta(acc_pairs, "smol", "adaptive"),
            "adaptive_vs_qwen": _bootstrap_delta(acc_pairs, "qwen", "adaptive"),
        },
        "sampled_frames": sum(len(clip["frames"]) for clip in test_clips),
        "clips": len(test_clips),
    }
    summary_path = OUT / f"{dataset}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT / f"{dataset}_per_clip.jsonl").open("w", encoding="utf-8") as handle:
        for idx, clip in enumerate(test_clips):
            handle.write(json.dumps({
                "clip": clip["id"], "label": clip["label"],
                "smol": {"phrase": smol_scores[idx]["result"]["phrase"], "pred": smol_scores[idx]["pred"], "latency_ms": smol_scores[idx]["result"]["latency_ms"]},
                "qwen": {"phrase": qwen_scores[idx]["result"]["phrase"], "pred": qwen_scores[idx]["pred"], "latency_ms": qwen_scores[idx]["result"]["latency_ms"]},
                "fixed": {"phrase": fixed_scores[idx]["result"]["phrase"], "pred": fixed_scores[idx]["pred"], "latency_ms": fixed_scores[idx]["result"]["latency_ms"], "qwen_calls": fixed_scores[idx]["result"]["uploads"]},
                "fixed_direct": {"phrase": fixed_direct_scores[idx]["result"]["phrase"], "pred": fixed_direct_scores[idx]["pred"], "latency_ms": fixed_direct_scores[idx]["result"]["latency_ms"], "qwen_calls": fixed_direct_scores[idx]["result"]["uploads"]},
                "adaptive": {"phrase": test_scores[idx]["result"]["phrase"], "pred": test_scores[idx]["pred"], "latency_ms": test_scores[idx]["result"]["latency_ms"], "qwen_calls": test_scores[idx]["result"]["uploads"]},
                "adaptive_semantic_margin": {"phrase": margin_scores[idx]["result"]["phrase"], "pred": margin_scores[idx]["pred"], "latency_ms": margin_scores[idx]["result"]["latency_ms"], "qwen_calls": margin_scores[idx]["result"]["uploads"]},
                "adaptive_policy": {"phrase": arbitration_scores[idx]["result"]["phrase"], "pred": arbitration_scores[idx]["pred"], "latency_ms": arbitration_scores[idx]["result"]["latency_ms"], "qwen_calls": arbitration_scores[idx]["result"]["uploads"]},
            }, ensure_ascii=False) + "\n")
    return summary


def run_dataset(dataset: str) -> dict:
    samples = load_or_prepare(dataset)
    infer_calibration(dataset, samples, "smol")
    infer_calibration(dataset, samples, "qwen")
    print(f"{dataset}: scoring calibration and test phrases", flush=True)
    return evaluate_dataset(dataset, samples)


def write_comparison_csv(datasets: list[str]) -> Path:
    fields = [
        "dataset", "branch", "correct", "total", "accuracy", "macro_accuracy",
        "mean_latency_ms", "p95_latency_ms", "mean_latency_ms_per_sampled_frame",
        "mean_qwen_calls_per_clip", "qwen_call_rate_per_frame",
        "mean_qwen_images_sent_per_clip", "qwen_image_rate_per_frame",
    ]
    path = OUT / "comparison.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for dataset in datasets:
            result = json.loads((OUT / f"{dataset}.json").read_text(encoding="utf-8"))
            for branch, metrics in result["branches"].items():
                values = {key: metrics.get(key) for key in fields[2:]}
                if values["mean_latency_ms_per_sampled_frame"] is None:
                    mean_frames = result["sampled_frames"] / result["clips"]
                    values["mean_latency_ms_per_sampled_frame"] = metrics["mean_latency_ms"] / mean_frames
                if values["mean_qwen_images_sent_per_clip"] is None:
                    values["mean_qwen_images_sent_per_clip"] = metrics.get("mean_frames_sent_per_clip", metrics["mean_qwen_calls_per_clip"])
                if values["qwen_image_rate_per_frame"] is None:
                    values["qwen_image_rate_per_frame"] = (
                        values["mean_qwen_images_sent_per_clip"] * result["clips"] / result["sampled_frames"]
                    )
                writer.writerow({"dataset": dataset, "branch": branch, **values})
    return path


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=["ucf101", "hmdb51"], default=["ucf101", "hmdb51"])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--infer-only", action="store_true")
    args = parser.parse_args()
    for dataset in args.datasets:
        samples = load_or_prepare(dataset)
        if args.prepare_only:
            print(dataset, "calibration frames ready", len(samples), flush=True)
            continue
        if args.infer_only:
            infer_calibration(dataset, samples, "smol")
            infer_calibration(dataset, samples, "qwen")
            continue
        result = run_dataset(dataset)
        print(json.dumps({
            dataset: result["branches"],
            "confidence_threshold": result["calibration"]["selection_rule"]["chosen"],
            "semantic_margin_threshold": result["calibration"]["semantic_margin_calibration"]["selection_rule"]["chosen"],
        }, indent=2), flush=True)
    if not args.prepare_only and not args.infer_only:
        print(f"Comparison table written to {write_comparison_csv(args.datasets)}", flush=True)


if __name__ == "__main__":
    main()
