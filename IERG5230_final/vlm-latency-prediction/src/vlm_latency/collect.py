from __future__ import annotations

import argparse
import io
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import BlipForConditionalGeneration, BlipProcessor

from .features import extract_image_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure BLIP captioning latency on real images.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--model", default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--num-samples", type=int, default=1000, help="0 means all images")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--num-ues", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--fp32", action="store_true", help="Use FP32 instead of FP16 on CUDA")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_nvml_reader(device_index: int = 0):
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

        def read() -> dict[str, float]:
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "gpu_util_pct": float(utilization.gpu),
                "gpu_mem_util_pct": float(utilization.memory),
                "gpu_mem_used_mb": float(memory.used / (1024**2)),
                "gpu_temp_c": float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)),
            }

        return read
    except Exception as exc:  # NVML is an optional measurement source.
        print(f"NVML unavailable ({exc}); GPU state columns will be NaN.")

        def empty() -> dict[str, float]:
            return {
                "gpu_util_pct": float("nan"),
                "gpu_mem_util_pct": float("nan"),
                "gpu_mem_used_mb": float("nan"),
                "gpu_temp_c": float("nan"),
            }

        return empty


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(requested)


def move_inputs(inputs: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    moved: dict[str, torch.Tensor] = {}
    for name, tensor in inputs.items():
        if tensor.is_floating_point():
            moved[name] = tensor.to(device=device, dtype=dtype, non_blocking=True)
        else:
            moved[name] = tensor.to(device=device, non_blocking=True)
    return moved


@torch.inference_mode()
def measure_one(
    image_bytes: bytes,
    processor: BlipProcessor,
    model: BlipForConditionalGeneration,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_start = time.perf_counter_ns()

    stage_start = time.perf_counter_ns()
    with Image.open(io.BytesIO(image_bytes)) as opened:
        image = opened.convert("RGB")
    decode_ms = (time.perf_counter_ns() - stage_start) / 1e6

    stage_start = time.perf_counter_ns()
    inputs = processor(images=image, return_tensors="pt")
    preprocess_ms = (time.perf_counter_ns() - stage_start) / 1e6

    stage_start = time.perf_counter_ns()
    inputs = move_inputs(inputs, device, dtype)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    h2d_ms = (time.perf_counter_ns() - stage_start) / 1e6

    stage_start = time.perf_counter_ns()
    generated = model.generate(
        **inputs,
        do_sample=False,
        num_beams=1,
        min_new_tokens=1,
        max_new_tokens=max_new_tokens,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    generate_ms = (time.perf_counter_ns() - stage_start) / 1e6

    stage_start = time.perf_counter_ns()
    caption = processor.decode(generated[0], skip_special_tokens=True)
    text_decode_ms = (time.perf_counter_ns() - stage_start) / 1e6
    latency_ms = (time.perf_counter_ns() - total_start) / 1e6
    return {
        "decode_ms": decode_ms,
        "preprocess_ms": preprocess_ms,
        "h2d_ms": h2d_ms,
        "generate_ms": generate_ms,
        "text_decode_ms": text_decode_ms,
        "latency_ms": latency_ms,
        "output_tokens": int(generated.shape[-1]),
        "caption": caption,
    }


def select_images(image_dir: Path, count: int, seed: int) -> list[Path]:
    paths = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.jpeg")) + sorted(image_dir.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No images found under {image_dir.resolve()}")
    rng = random.Random(seed)
    rng.shuffle(paths)
    return paths if count <= 0 else paths[: min(count, len(paths))]


def write_metadata(path: Path, args: argparse.Namespace, device: torch.device, dtype: torch.dtype, sample_count: int) -> None:
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "sample_count": sample_count,
        "seed": args.seed,
        "warmup": args.warmup,
        "num_ues": args.num_ues,
        "max_new_tokens": args.max_new_tokens,
        "device": str(device),
        "dtype": str(dtype),
        "gpu_name": gpu_name,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers_model_revision": "default",
        "target_definition": "JPEG bytes in memory to decoded caption; feature extraction excluded",
    }
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.num_ues < 1:
        raise ValueError("--num-ues must be positive")
    seed_everything(args.seed)
    device = choose_device(args.device)
    dtype = torch.float32 if args.fp32 or device.type == "cpu" else torch.float16
    images = select_images(args.image_dir, args.num_samples, args.seed)
    output_csv = args.output_csv.resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    completed: set[str] = set()
    rows: list[dict[str, Any]] = []
    if args.resume and output_csv.exists():
        previous = pd.read_csv(output_csv)
        rows = previous.to_dict(orient="records")
        completed = set(previous["image_name"].astype(str))
        print(f"Resuming after {len(rows)} completed requests")

    print(f"Loading {args.model} on {device} with {dtype}")
    processor = BlipProcessor.from_pretrained(args.model, use_fast=False)
    model = BlipForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    model = model.to(device).eval()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    warmup_bytes = images[0].read_bytes()
    print(f"Running {args.warmup} warm-up iterations (not recorded)")
    for _ in range(args.warmup):
        measure_one(warmup_bytes, processor, model, device, dtype, args.max_new_tokens)

    nvml_read = get_nvml_reader()
    request_id = len(rows)
    for path in tqdm(images, desc="Measuring VLM latency"):
        if path.name in completed:
            continue
        image_bytes = path.read_bytes()
        features, _ = extract_image_features(image_bytes)
        gpu_state = nvml_read()
        arrival_ns = time.perf_counter_ns()
        timings = measure_one(image_bytes, processor, model, device, dtype, args.max_new_tokens)
        row: dict[str, Any] = {
            "request_id": request_id,
            "ue_id": request_id % args.num_ues,
            "arrival_monotonic_ms": arrival_ns / 1e6,
            "image_name": path.name,
            **features,
            **gpu_state,
            **timings,
        }
        rows.append(row)
        request_id += 1
        if request_id % 25 == 0:
            pd.DataFrame(rows).to_csv(output_csv, index=False)
    frame = pd.DataFrame(rows).sort_values("request_id").reset_index(drop=True)
    frame.to_csv(output_csv, index=False)
    write_metadata(output_csv.with_suffix(".meta.json"), args, device, dtype, len(frame))
    print(frame["latency_ms"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_string())
    print(f"Saved {len(frame)} measured requests to {output_csv}")


if __name__ == "__main__":
    main()

