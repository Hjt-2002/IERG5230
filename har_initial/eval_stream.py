"""Replay each trimmed clip at 1 fps and keep the live policy inside that clip.

Frames are taken at t = 0, 1, 2, ... seconds while a frame still exists. The
segment and the leave streak start empty on every clip. An upload sends the
latest 1, 2, or 3 of those frames, which is the phone's ring buffer, not the
whole clip. The Qwen-only baseline calls Qwen once per sampled frame.

Results go to eval_video_results_1fps. The three-frame study in
eval_video_results is left as it was. Latency is laptop compute only: pixel
checks, SmolVLM, Qwen, and phrase similarity. The one-second capture gap and
the network are not added.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

import eval_clients
import policy
import vlm
from eval_client_timeline import _client_summary, _windows
from eval_video import (
    CONF_GRID,
    QWEN_TOKENS,
    SIM_GRID,
    SMOL_TOKENS,
    abs_path,
    append_jsonl,
    class_sentence,
    frames_ready,
    load_json,
    pack,
    read_jsonl,
    rel,
    warmup,
    write_csv,
    write_jpeg,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "eval_video_results_1fps"
FRAME_ROOT = DATA / "frames_1fps"
BUFFER = 3
CLIENTS = (1, 2, 4, 8, 16)
SEED = 0


def second_indexes(count: int, fps: float) -> list[int]:
    """Frame indexes at each integer second that still falls inside the clip."""
    if count <= 0:
        raise RuntimeError("video has no frames")
    if fps <= 1:
        fps = 25.0
    last_second = int((count - 1) / fps)
    indexes: list[int] = []
    for second in range(last_second + 1):
        index = min(count - 1, int(round(second * fps)))
        if not indexes or index != indexes[-1]:
            indexes.append(index)
    return indexes or [0]


def window_bounds(index: int, limit: int = BUFFER) -> tuple[int, int]:
    """Inclusive 1-fps indexes of the frames an upload at `index` would send."""
    return max(0, index - (limit - 1)), index


def _step_sum(steps: list[tuple]) -> float:
    total = 0.0
    for step in steps:
        if step[0] == "gpu":
            total += step[1] + step[2]
        else:
            total += step[1]
    return total


def walk_live(frames: list[dict], branch: str, conf_threshold: float, sim_threshold: float, qwen_window, similarity) -> dict:
    """Smol or hybrid over one clip. `qwen_window(start, end)` sees the live buffer."""
    segment = ""
    leave = 0
    previous_pixels = None
    steps: list[tuple] = []
    uploads = 0
    skips = 0
    smol_calls = 0
    windows: list[tuple[int, int]] = []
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
        confidence = frame.get("smol_confidence")
        if branch == "smol":
            if sentence:
                segment = sentence
            continue
        unsure = confidence is None or float(confidence) < conf_threshold
        if not unsure and segment:
            score, elapsed = similarity(sentence, segment)
            steps.append(("cpu", elapsed))
            if score >= sim_threshold:
                leave = 0
                continue
            leave += 1
            if leave < policy.LEAVE_LIMIT:
                continue
        if not unsure and not segment:
            if sentence:
                segment = sentence
            leave = 0
            continue
        start, end = window_bounds(index)
        got = qwen_window(start, end)
        windows.append((start, end))
        qwen_phrase = policy.clean_phrase(got.get("raw") or "")
        tail = 0.0
        agreement_phone = 0.0
        if sentence or qwen_phrase:
            agreement_phone, elapsed = similarity(sentence, qwen_phrase)
            tail += elapsed
        agreement_prev = 0.0
        if segment and qwen_phrase:
            agreement_prev, elapsed = similarity(segment, qwen_phrase)
            tail += elapsed
        steps.append(("gpu", float(got.get("ms") or 0.0), tail))
        decision = policy.outcome_qwen(
            sentence,
            segment,
            qwen_phrase,
            agreement_phone,
            agreement_prev,
            sim_threshold,
            end - start + 1,
        )
        segment = decision["final"]
        leave = 0
        uploads += 1
    return {
        "phrase": segment,
        "latency_ms": round(_step_sum(steps), 1),
        "uploads": uploads,
        "skips": skips,
        "smol_calls": smol_calls,
        "frames": len(frames),
        "frames_sent": sum(end - start + 1 for start, end in windows),
        "steps": steps,
        "windows": windows,
    }


def walk_qwen(frame_rows: list[dict]) -> dict:
    """One single-image Qwen call per sampled frame. The phrase is the last non-empty frame."""

    def qwen_frame(index: int) -> dict:
        row = frame_rows[index]
        return {"raw": row.get("raw") or "", "ms": float(row.get("compute_ms") or 0.0)}

    result = policy.simulate(
        "qwen",
        [{} for _ in frame_rows],
        policy.CONFIDENCE_DEFAULT,
        policy.SIM_THRESHOLD,
        lambda count: {"raw": "", "ms": 0.0},
        lambda left, right: (0.0, 0.0),
        qwen_frame,
    )
    result["steps"] = [("gpu", float(row.get("compute_ms") or 0.0), 0.0) for row in frame_rows]
    result["frames"] = len(frame_rows)
    result["frames_sent"] = len(frame_rows)
    result["windows"] = [(index, index) for index in range(len(frame_rows))]
    return result


def _self_check() -> None:
    policy._self_check()
    eval_clients._self_check()
    assert second_indexes(156, 25.0) == [0, 25, 50, 75, 100, 125, 150]
    assert second_indexes(1, 30.0) == [0]
    assert window_bounds(0) == (0, 0)
    assert window_bounds(1) == (0, 1)
    assert window_bounds(4) == (2, 4)

    solid = lambda value: bytes([value]) * (policy.PIXEL_SIDE * policy.PIXEL_SIDE)

    def frame(value, phrase, confidence, smol_ms=200.0):
        return {
            "pixels": solid(value),
            "pixel_ms": 1.0,
            "smol_raw": phrase,
            "smol_confidence": confidence,
            "smol_ms": smol_ms,
        }

    def similarity(left, right):
        same = policy.clean_phrase(left) == policy.clean_phrase(right) and policy.clean_phrase(left) != ""
        return (1.0 if same else 0.1, 5.0)

    def same_window(start, end):
        return {"raw": "cycling", "ms": 100.0}

    quiet = [frame(0, "sitting", 0.9), frame(0, "running", 0.9), frame(0, "cycling", 0.9)]
    skipped = walk_live(quiet, "smol", 0.5, 0.7, same_window, similarity)
    assert skipped["smol_calls"] == 1 and skipped["skips"] == 2 and skipped["phrase"] == "sitting", skipped

    changed = [frame(0, "sitting", 0.9), frame(80, "running", 0.9), frame(160, "dancing", 0.9)]
    hybrid = walk_live(changed, "hybrid", 0.5, 0.7, same_window, similarity)
    mirrored = policy.simulate("hybrid", changed, 0.5, 0.7, lambda count: {"raw": "cycling", "ms": 100.0}, similarity)
    assert hybrid["windows"] == [(0, 2)] and hybrid["uploads"] == 1 and hybrid["phrase"] == mirrored["phrase"], hybrid
    assert hybrid["latency_ms"] == mirrored["latency_ms"], (hybrid["latency_ms"], mirrored["latency_ms"])

    returned = [frame(0, "sitting", 0.9), frame(80, "running", 0.9), frame(160, "sitting", 0.9)]
    held = walk_live(returned, "hybrid", 0.5, 0.7, same_window, similarity)
    assert held["windows"] == [] and held["phrase"] == "sitting", held

    early = [frame(0, "sitting", 0.9), frame(80, "running", 0.2)]
    uploaded = walk_live(early, "hybrid", 0.5, 0.7, same_window, similarity)
    assert uploaded["windows"] == [(0, 1)] and uploaded["phrase"] == "cycling", uploaded

    calls: list[tuple[int, int]] = []

    def record(start, end):
        calls.append((start, end))
        return {"raw": "cycling", "ms": 80.0}

    low = [frame(index * 10, f"phrase-{index}", 0.1) for index in range(5)]
    streamed = walk_live(low, "hybrid", 0.5, 0.7, record, similarity)
    assert calls == [(0, 0), (0, 1), (0, 2), (1, 3), (2, 4)], calls
    assert streamed["uploads"] == 5 and streamed["frames_sent"] == 12, streamed

    alone = eval_clients.simulate_queue([[{"label": "a", "phrase": hybrid["phrase"], "steps": hybrid["steps"]}]])
    assert abs(alone["rows"][0]["latency_ms"] - _step_sum(hybrid["steps"])) < 1e-4
    assert alone["rows"][0]["wait_ms"] == 0.0
    print("stream self-check ok")


def _source_clips(dataset: str) -> list[dict]:
    path = ROOT / "eval_video_results" / dataset / "clips.json"
    clips = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(clips, list) or not clips:
        raise RuntimeError(f"{path} has no clips")
    return clips


def _write_manifest(path: Path, source: list[dict], stored: dict[str, dict]) -> None:
    ordered = [stored[item["id"]] for item in source if item["id"] in stored]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(ordered), encoding="utf-8")
    temporary.replace(path)


def _write_jpeg(image, dest: Path) -> None:
    temporary = dest.with_suffix(".partial")
    write_jpeg(image, temporary)
    temporary.replace(dest)


def _read_all(cap) -> list:
    decoded = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        decoded.append(frame)
    return decoded


def _grab_indexes(cap, count: int, fps: float) -> tuple[list[int], dict]:
    indexes = second_indexes(count, fps)
    wanted = set(indexes)
    images = {}
    current = 0
    last = max(indexes)
    while current <= last:
        if current in wanted and current not in images:
            ok, frame = cap.read()
            if not ok:
                break
            images[current] = frame
        elif not cap.grab():
            break
        current += 1
    missing = [index for index in indexes if index not in images]
    if missing:
        raise RuntimeError(f"decoded {sorted(images)}, wanted {indexes}")
    return indexes, images


def sample_seconds(video: Path, dest_dir: Path, identity: str) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 1:
        fps = 25.0
    try:
        if count <= 0:
            decoded = _read_all(cap)
            if not decoded:
                raise RuntimeError(f"no frames in {video}")
            count = len(decoded)
            indexes = second_indexes(count, fps)
            images = {index: decoded[index] for index in indexes}
        else:
            try:
                indexes, images = _grab_indexes(cap, count, fps)
            except RuntimeError:
                # The container frame count is often a frame or two past the last decodable frame.
                cap.release()
                cap = cv2.VideoCapture(str(video))
                if not cap.isOpened():
                    raise RuntimeError(f"could not reopen {video}")
                decoded = _read_all(cap)
                if not decoded:
                    raise RuntimeError(f"no frames in {video}")
                count = len(decoded)
                indexes = second_indexes(count, fps)
                images = {index: decoded[index] for index in indexes}
    finally:
        cap.release()
    dest_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for order, index in enumerate(indexes):
        dest = dest_dir / f"{identity}_{order}.jpg"
        if not dest.exists() or dest.stat().st_size == 0:
            _write_jpeg(images[index], dest)
        frames.append(rel(dest))
    return {
        "frames": frames,
        "fps": round(fps, 4),
        "source_frames": count,
        "duration_s": round(count / fps, 3),
        "sample_indexes": indexes,
    }


def prepare_dataset(dataset: str, limit: int) -> list[dict]:
    source = _source_clips(dataset)
    chosen = source[:limit] if limit else source
    manifest = OUT / dataset / "clips.json"
    stored = {item["id"]: item for item in load_json(manifest, []) if isinstance(item, dict) and item.get("id")}
    skipped_path = OUT / dataset / "skipped.json"
    skipped = [item for item in load_json(skipped_path, []) if isinstance(item, dict)]
    failed = {item.get("source") for item in skipped}
    done = []
    for number, item in enumerate(chosen, start=1):
        cached = stored.get(item["id"])
        if cached and frames_ready(cached) and cached.get("duration_s"):
            done.append(cached)
        elif item["source"] in failed:
            continue
        else:
            video = abs_path(item["video"])
            try:
                sampled = sample_seconds(video, FRAME_ROOT / dataset, item["id"])
            except Exception as exc:  # noqa: BLE001
                print(f"{dataset} skip {item['source']}: {exc}", flush=True)
                skipped.append({"source": item["source"], "error": str(exc)})
                failed.add(item["source"])
                skipped_path.parent.mkdir(parents=True, exist_ok=True)
                skipped_path.write_text(json.dumps(skipped), encoding="utf-8")
                continue
            record = {
                "id": item["id"],
                "label": item["label"],
                "source": item["source"],
                "video": item["video"],
                **sampled,
            }
            stored[item["id"]] = record
            done.append(record)
        if number % 50 == 0 or number == len(chosen):
            _write_manifest(manifest, source, stored)
            print(f"{dataset} sampled {number}/{len(chosen)}", flush=True)
    _write_manifest(manifest, source, stored)
    if not done:
        raise RuntimeError(f"{dataset} produced no clips")
    return done


def sampling_stats(clips: list[dict]) -> dict:
    counts = [len(clip["frames"]) for clip in clips]
    durations = [float(clip["duration_s"]) for clip in clips]
    return {
        "clips": len(clips),
        "frames": sum(counts),
        "mean_frames": round(statistics.mean(counts), 2),
        "median_frames": round(float(statistics.median(counts)), 2),
        "min_frames": min(counts),
        "max_frames": max(counts),
        "mean_duration_s": round(statistics.mean(durations), 2),
        "median_duration_s": round(float(statistics.median(durations)), 2),
    }


def _release(model, processor) -> None:
    del model, processor
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_smol(dataset: str, clips: list[dict], model, processor) -> None:
    path = OUT / dataset / "smol.jsonl"
    done = read_jsonl(path)
    pending = [(clip, index) for clip in clips for index in range(len(clip["frames"])) if (clip["id"], index) not in done]
    if not pending:
        print(f"{dataset} smol: cache has {len(done)} frames", flush=True)
        return
    print(f"{dataset} smol: {len(pending)} frames", flush=True)
    started = time.perf_counter()
    for number, (clip, index) in enumerate(pending, start=1):
        image = Image.open(abs_path(clip["frames"][index])).convert("RGB")
        try:
            generated = vlm.generate("smolvlm", model, processor, image, vlm.SMOL_PROMPT, SMOL_TOKENS)
            row = {
                "clip": clip["id"],
                "frame": index,
                "label": clip["label"],
                "raw": generated["raw"],
                "confidence": generated["confidence"],
                "compute_ms": generated["compute_ms"],
            }
        finally:
            image.close()
        append_jsonl(path, row)
        if number == 1 or number % 25 == 0 or number == len(pending):
            elapsed = time.perf_counter() - started
            rate = number / elapsed if elapsed else 0
            left = (len(pending) - number) / rate if rate else 0
            print(
                f"{dataset} smol {number}/{len(pending)} {row['compute_ms']} ms, about {left / 60:.1f} min left",
                flush=True,
            )


def read_windows(path: Path) -> dict:
    rows: dict = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("error") or row.get("compute_ms") is None:
            continue
        rows[(row["clip"], int(row["start"]), int(row["end"]))] = row
    return rows


class WindowCache:
    def __init__(self, dataset: str, model, processor):
        self.dataset = dataset
        self.model = model
        self.processor = processor
        self.path = OUT / dataset / "qwen_window.jsonl"
        self.rows = read_windows(self.path)
        self.generated = 0
        self.started = time.perf_counter()

    def get(self, clip: dict, start: int, end: int) -> dict:
        key = (clip["id"], start, end)
        cached = self.rows.get(key)
        if cached is not None:
            return {"raw": cached.get("raw") or "", "ms": float(cached["compute_ms"])}
        images = [Image.open(abs_path(clip["frames"][index])).convert("RGB") for index in range(start, end + 1)]
        prompt = vlm.FRAME_PROMPT if len(images) > 1 else vlm.SMOL_PROMPT
        try:
            generated = vlm.generate("qwen", self.model, self.processor, images, prompt, QWEN_TOKENS)
        finally:
            for image in images:
                image.close()
        row = {
            "clip": clip["id"],
            "start": start,
            "end": end,
            "label": clip["label"],
            "raw": generated["raw"],
            "compute_ms": generated["compute_ms"],
        }
        append_jsonl(self.path, row)
        self.rows[key] = row
        self.generated += 1
        if self.generated == 1 or self.generated % 20 == 0:
            elapsed = time.perf_counter() - self.started
            rate = self.generated / elapsed if elapsed else 0
            print(
                f"{self.dataset} qwen new {self.generated} {generated['compute_ms']} ms window {start}-{end} {rate:.2f}/s",
                flush=True,
            )
        return {"raw": row["raw"], "ms": float(row["compute_ms"])}


def run_qwen_frames(dataset: str, clips: list[dict], cache: WindowCache) -> None:
    pending = [
        (clip, index)
        for clip in clips
        for index in range(len(clip["frames"]))
        if (clip["id"], index, index) not in cache.rows
    ]
    if not pending:
        print(f"{dataset} qwen frames: cache covers every sampled frame", flush=True)
        return
    print(f"{dataset} qwen frames: {len(pending)} single-image calls", flush=True)
    started = time.perf_counter()
    for number, (clip, index) in enumerate(pending, start=1):
        cache.get(clip, index, index)
        if number == 1 or number % 25 == 0 or number == len(pending):
            elapsed = time.perf_counter() - started
            rate = number / elapsed if elapsed else 0
            left = (len(pending) - number) / rate if rate else 0
            print(f"{dataset} qwen-frame {number}/{len(pending)} about {left / 60:.1f} min left", flush=True)


def make_similarity():
    cache: dict[tuple[str, str], tuple[float, float]] = {}

    def similarity(left: str, right: str) -> tuple[float, float]:
        key = (vlm.canon(left), vlm.canon(right))
        if not key[0] or not key[1]:
            return 0.0, 0.0
        order = key if key[0] <= key[1] else (key[1], key[0])
        if order not in cache:
            started = time.perf_counter()
            score = vlm.phrase_similarity(left, right)
            cache[order] = (score, (time.perf_counter() - started) * 1000)
        return cache[order]

    return similarity


def load_prepared(clips: list[dict], smol_rows: dict) -> list[tuple[dict, list[dict]]]:
    prepared = []
    for clip in clips:
        frames = []
        for index, frame_path in enumerate(clip["frames"]):
            row = smol_rows.get((clip["id"], index))
            if row is None or row.get("compute_ms") is None:
                raise RuntimeError(f"missing SmolVLM frame {clip['id']} #{index}")
            started = time.perf_counter()
            with Image.open(abs_path(frame_path)) as image:
                pixels = policy.pixel_signature(image.convert("RGB"))
            frames.append(
                {
                    "pixels": pixels,
                    "pixel_ms": (time.perf_counter() - started) * 1000,
                    "smol_raw": row.get("raw") or "",
                    "smol_confidence": row.get("confidence"),
                    "smol_ms": float(row["compute_ms"]),
                }
            )
        prepared.append((clip, frames))
    return prepared


def fill_windows(dataset: str, clips: list[dict], cache: WindowCache) -> None:
    smol_rows = read_jsonl(OUT / dataset / "smol.jsonl")
    prepared = load_prepared(clips, smol_rows)
    similarity = make_similarity()
    print(f"{dataset} fill: {len(cache.rows)} Qwen windows cached before the grid", flush=True)
    for confidence in CONF_GRID:
        for similarity_threshold in SIM_GRID:
            before = cache.generated
            for clip, frames in prepared:
                walk_live(
                    frames,
                    "hybrid",
                    confidence,
                    similarity_threshold,
                    lambda start, end, clip=clip: cache.get(clip, start, end),
                    similarity,
                )
            print(
                f"{dataset} fill confidence={confidence} similarity={similarity_threshold} "
                f"new_windows={cache.generated - before}",
                flush=True,
            )
    print(f"{dataset} fill done, {len(cache.rows)} windows", flush=True)


def _single_rows(clip: dict, windows: dict) -> list[dict]:
    rows = []
    for index in range(len(clip["frames"])):
        row = windows.get((clip["id"], index, index))
        if row is None or row.get("compute_ms") is None:
            raise RuntimeError(f"missing per-frame Qwen {clip['id']} #{index}")
        rows.append(row)
    return rows


def _diagnostics(rows: list[dict]) -> dict:
    total_frames = sum(int(row["frames"]) for row in rows)
    skips = sum(int(row["skips"]) for row in rows)
    uploads = [int(row["uploads"]) for row in rows]
    sent = [int(row["frames_sent"]) for row in rows]
    mistakes = []
    for row in rows:
        if row["pred"] == row["label"] or len(mistakes) >= 8:
            continue
        mistakes.append(
            {"label": row["label"], "pred": row["pred"], "phrase": row["phrase"], "latency_ms": row["latency_ms"]}
        )
    return {
        "mean_uploads": round(sum(uploads) / len(rows), 4) if rows else None,
        "mean_frames": round(total_frames / len(rows), 4) if rows else None,
        "mean_frames_sent": round(sum(sent) / len(rows), 4) if rows else None,
        "call_rate": round(sum(uploads) / total_frames, 4) if total_frames else None,
        "skip_rate": round(skips / total_frames, 4) if total_frames else None,
        "examples": mistakes,
    }


def _score_row(clip: dict, result: dict, predict) -> dict:
    pred, score = predict(result["phrase"])
    return {
        "id": clip["id"],
        "label": clip["label"],
        "phrase": result["phrase"],
        "pred": pred,
        "match_score": score,
        "latency_ms": result["latency_ms"],
        "uploads": result["uploads"],
        "skips": result["skips"],
        "smol_calls": result["smol_calls"],
        "frames": result["frames"],
        "frames_sent": result["frames_sent"],
    }


def score_dataset(dataset: str, clips: list[dict]) -> tuple[dict, list[dict]]:
    smol_rows = read_jsonl(OUT / dataset / "smol.jsonl")
    windows = read_windows(OUT / dataset / "qwen_window.jsonl")
    prepared = load_prepared(clips, smol_rows)
    options = [{"id": label, "en": class_sentence(label), "zh": ""} for label in sorted({clip["label"] for clip in clips})]
    vlm.load_phrase_encoder()
    pred_cache: dict[str, tuple[str | None, float | None]] = {}

    def predict(phrase: str) -> tuple[str | None, float | None]:
        key = vlm.canon(phrase)
        if not key:
            return None, None
        if key not in pred_cache:
            match = vlm.rank_text(phrase, options, limit=1)[0]
            pred_cache[key] = (match["id"], match["score"])
        return pred_cache[key]

    similarity = make_similarity()

    def cached_window(clip: dict, start: int, end: int) -> dict:
        row = windows.get((clip["id"], start, end))
        if row is None or row.get("compute_ms") is None:
            raise RuntimeError(f"{dataset} is missing Qwen window {clip['id']} {start}-{end}. Run without --score-only.")
        return {"raw": row.get("raw") or "", "ms": float(row["compute_ms"])}

    smol_rows_scored = []
    qwen_rows_scored = []
    traces = []
    for clip, frames in prepared:
        smol = walk_live(frames, "smol", policy.CONFIDENCE_DEFAULT, policy.SIM_THRESHOLD, lambda start, end: {"raw": "", "ms": 0.0}, similarity)
        smol_rows_scored.append(_score_row(clip, smol, predict))
        qwen = walk_qwen(_single_rows(clip, windows))
        qwen_rows_scored.append(_score_row(clip, qwen, predict))
        traces.append({"id": clip["id"], "label": clip["label"], "qwen": qwen})

    sensitivity = []
    default_hybrid = None
    for confidence in CONF_GRID:
        for similarity_threshold in SIM_GRID:
            hybrid_rows = []
            for clip, frames in prepared:
                hybrid = walk_live(
                    frames,
                    "hybrid",
                    confidence,
                    similarity_threshold,
                    lambda start, end, clip=clip: cached_window(clip, start, end),
                    similarity,
                )
                hybrid_rows.append(_score_row(clip, hybrid, predict))
                if confidence == policy.CONFIDENCE_DEFAULT and similarity_threshold == policy.SIM_THRESHOLD:
                    traces[len(hybrid_rows) - 1]["hybrid"] = hybrid
            extra = _diagnostics(hybrid_rows)
            packed = pack(hybrid_rows, extra)
            packed["confidence"] = confidence
            packed["similarity"] = similarity_threshold
            sensitivity.append(packed)
            if confidence == policy.CONFIDENCE_DEFAULT and similarity_threshold == policy.SIM_THRESHOLD:
                default_hybrid = packed
    missing = [item["id"] for item in traces if "hybrid" not in item]
    if missing:
        raise RuntimeError(f"{dataset} did not trace the default hybrid for {missing[:3]}")
    body = {
        "sampling": sampling_stats(clips),
        "smol": pack(smol_rows_scored, _diagnostics(smol_rows_scored)),
        "qwen": pack(qwen_rows_scored, _diagnostics(qwen_rows_scored)),
        "hybrid": default_hybrid,
        "sensitivity": sensitivity,
    }
    return body, traces


def _write_clients(reports: list[dict], seed: int) -> None:
    payload = {
        "seed": seed,
        "confidence": policy.CONFIDENCE_DEFAULT,
        "similarity": policy.SIM_THRESHOLD,
        "sampling": "One frame per second across each trimmed clip. The segment resets on the next clip.",
        "buffer": BUFFER,
        "server": "One FIFO queue. Qwen holds the GPU. Phrase similarity uses the CPU after the GPU is released.",
        "clients": "Clips are shuffled and dealt round-robin. Every client starts at time 0 and runs its clips back to back.",
        "service_time": (
            "Laptop PyTorch times measured for this 1 fps run. SmolVLM is float32. "
            "Qwen is bfloat16. Hybrid uploads the latest 1 to 3 frames as one GPU job. "
            "The Qwen-only line is one GPU job per sampled frame. This is not phone WebGPU time and does not include the network."
        ),
        "qwen_baseline": "Each sampled frame is one single-image Qwen call. The clip phrase is the last non-empty frame. Latency is the sum of those calls.",
        "reports": reports,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clients.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fields = [
        "dataset",
        "policy",
        "clients",
        "accuracy",
        "correct",
        "clips",
        "mean_latency_ms",
        "p95_latency_ms",
        "mean_wait_ms",
        "p95_wait_ms",
        "gpu_busy",
        "makespan_ms",
        "client_mean_min_ms",
        "client_mean_max_ms",
    ]
    with (OUT / "clients.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)


def timeline_report(dataset: str, traces: list[dict]) -> dict:
    report = {"dataset": dataset, "policies": []}
    for policy_name, field in (("hybrid", "hybrid"), ("qwen", "qwen")):
        jobs = [{**item[field], "label": item["label"]} for item in traces]
        counts = []
        for count in CLIENTS:
            result = eval_clients.simulate_queue(eval_clients.assign(jobs, count, SEED))
            rows = result["rows"]
            windows = _windows(rows)
            usable = [item for item in windows if item["p95_spread"] is not None]
            worst_window = max(usable, key=lambda item: item["p95_spread"]) if usable else None
            clients = _client_summary(rows)
            worst_clip = max(clients, key=lambda item: item["max_ms"]) if clients else None
            counts.append(
                {
                    "clients": count,
                    "makespan_s": round(result["makespan_ms"] / 1000, 1),
                    "max_p95_spread": None if worst_window is None else worst_window["p95_spread"],
                    "max_spread_window_s": None if worst_window is None else [worst_window["start_s"], worst_window["end_s"]],
                    "max_spread_clients": None
                    if worst_window is None
                    else [worst_window["fastest_client"], worst_window["slowest_client"]],
                    "worst_clip_client": None if worst_clip is None else worst_clip["client"],
                    "worst_clip_ms": None if worst_clip is None else worst_clip["max_ms"],
                    "worst_clip_finish_s": None if worst_clip is None else worst_clip["max_finish_s"],
                    "client_p95_min_ms": None if not clients else min(item["p95_ms"] for item in clients),
                    "client_p95_max_ms": None if not clients else max(item["p95_ms"] for item in clients),
                    "clients_overall": clients,
                    "windows": windows,
                }
            )
            spread = None if worst_window is None else worst_window["p95_spread"]
            worst_ms = None if worst_clip is None else worst_clip["max_ms"]
            print(f"{dataset} timeline {policy_name} clients={count} spread={spread} worst={worst_ms}", flush=True)
        report["policies"].append({"policy": policy_name, "counts": counts})
    return report


def _protocol(device: str) -> dict:
    return {
        "sampling": "One frame at each integer second from 0 while a frame still exists. fps at or below 1 is treated as 25.",
        "state": "The segment and the leave streak reset at the start of every clip.",
        "buffer": BUFFER,
        "hybrid_upload": "The latest 1, 2, or 3 sampled frames, matching the live ring buffer.",
        "qwen_baseline": "Each sampled frame is a separate one-image Qwen call. The clip phrase is the last non-empty frame. Latency is the sum of those calls.",
        "ucf101": "The same prepared testlist01 clips as eval_video_results.",
        "hmdb51": "The same prepared test-list clips as eval_video_results.",
        "matcher": "BAAI/bge-small-en-v1.5 mean-pool cosine, argmax over class sentences.",
        "latency": "Sum of pixel checks, SmolVLM generates, Qwen generates, and phrase-encoder calls used for that clip. No network round-trip and no inserted one-second capture wait.",
        "pixel_mad_max": policy.PIXEL_MAD_MAX,
        "leave_limit": policy.LEAVE_LIMIT,
        "confidence": policy.CONFIDENCE_DEFAULT,
        "similarity": policy.SIM_THRESHOLD,
        "smol_max_new_tokens": SMOL_TOKENS,
        "qwen_max_new_tokens": QWEN_TOKENS,
        "device": device,
        "smol_runtime": "PyTorch float32 on this machine. This is not the phone WebGPU timing.",
        "qwen_runtime": "PyTorch bfloat16 on this machine. Single-frame and multi-frame calls in this directory were measured in this run.",
        "note": "A phrase matched to the clip label is not the official video accuracy of either dataset.",
    }


def _write_summary(summary: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(OUT / "sensitivity.csv", summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="ucf101,hmdb51")
    parser.add_argument("--limit", type=int, default=0, help="Use the first N prepared clips. 0 means the full list.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    _self_check()
    selected = [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = [name for name in selected if name not in {"ucf101", "hmdb51"}]
    if unknown:
        raise SystemExit(f"Unknown dataset: {', '.join(unknown)}")
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    prepared = {}
    for name in selected:
        clips = prepare_dataset(name, args.limit)
        prepared[name] = clips
        print(f"{name}: {json.dumps(sampling_stats(clips))}", flush=True)
    if args.prepare_only:
        return
    device = str(vlm.pick_device())
    if not args.score_only:
        needs_smol = False
        for name, clips in prepared.items():
            done = read_jsonl(OUT / name / "smol.jsonl")
            if any((clip["id"], index) not in done for clip in clips for index in range(len(clip["frames"]))):
                needs_smol = True
                break
        if needs_smol:
            print(f"smol on {device}", flush=True)
            model, processor = vlm.load_smolvlm(vlm.pick_device())
            try:
                warmup("smolvlm", model, processor, 1)
                for name, clips in prepared.items():
                    run_smol(name, clips, model, processor)
            finally:
                _release(model, processor)
        else:
            print("smol: caches are complete", flush=True)
        print(f"qwen on {device}", flush=True)
        model, processor = vlm.load_qwen(vlm.pick_device())
        caches = {}
        try:
            warmup("qwen", model, processor, 1)
            warmup("qwen", model, processor, 3)
            for name, clips in prepared.items():
                caches[name] = WindowCache(name, model, processor)
                run_qwen_frames(name, clips, caches[name])
            vlm.load_phrase_encoder()
            for name, clips in prepared.items():
                fill_windows(name, clips, caches[name])
        finally:
            _release(model, processor)
            caches.clear()
    summary = {
        "protocol": _protocol(device),
        "started": started,
        "limit": args.limit,
        "datasets": {},
    }
    reports: list[dict] = []
    timeline = {
        "bins": 8,
        "binning": "Equal slices of the run, by the moment each clip finishes.",
        "seed": SEED,
        "confidence": policy.CONFIDENCE_DEFAULT,
        "similarity": policy.SIM_THRESHOLD,
        "sampling": "One frame per second across each trimmed clip.",
        "datasets": [],
    }
    for name, clips in prepared.items():
        print(f"{name}: scoring", flush=True)
        body, traces = score_dataset(name, clips)
        summary["datasets"][name] = body
        _write_summary(summary)
        print(
            f"{name} acc smol={body['smol']['accuracy']} qwen={body['qwen']['accuracy']} "
            f"hybrid={body['hybrid']['accuracy']} uploads hybrid={body['hybrid']['mean_uploads']} "
            f"qwen={body['qwen']['mean_uploads']} frames={body['sampling']['mean_frames']}",
            flush=True,
        )
        reports.extend(eval_clients.run_dataset(name, traces, list(CLIENTS), SEED))
        _write_clients(reports, SEED)
        timeline["datasets"].append(timeline_report(name, traces))
        (OUT / "clients_timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
        del traces
        gc.collect()
    summary["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    _write_summary(summary)
    print(json.dumps({name: summary["datasets"][name]["sampling"] for name in prepared}, indent=2), flush=True)


if __name__ == "__main__":
    main()
