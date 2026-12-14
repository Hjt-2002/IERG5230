from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from tqdm import tqdm


class RequestImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_dir: Path, transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        path = self.image_dir / str(row["image_name"])
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        return self.transform(image), int(row["request_id"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract lightweight semantic image embeddings for latency prediction.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    frame = pd.read_csv(args.input_csv).sort_values("request_id").reset_index(drop=True)

    weights = MobileNet_V3_Small_Weights.DEFAULT
    network = mobilenet_v3_small(weights=weights)
    network.classifier = nn.Identity()
    network = network.to(device=device, dtype=dtype).eval()
    dataset = RequestImageDataset(frame, args.image_dir, weights.transforms())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    embeddings: list[np.ndarray] = []
    request_ids: list[np.ndarray] = []
    warmup_images, _ = next(iter(loader))
    warmup_images = warmup_images.to(device=device, dtype=dtype, non_blocking=True)
    with torch.inference_mode():
        for _ in range(args.warmup):
            network(warmup_images)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for images, ids in tqdm(loader, desc="MobileNetV3 semantic embeddings"):
            images = images.to(device=device, dtype=dtype, non_blocking=True)
            values = network(images)
            embeddings.append(values.float().cpu().numpy())
            request_ids.append(ids.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    output = args.output_npz.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        request_id=np.concatenate(request_ids),
        embedding=np.concatenate(embeddings).astype(np.float32),
    )
    metadata = {
        "backbone": "torchvision/mobilenet_v3_small/IMAGENET1K_V1",
        "device": str(device),
        "dtype": str(dtype),
        "sample_count": len(frame),
        "embedding_dim": int(embeddings[0].shape[1]),
        "total_seconds_including_image_decode_and_preprocess": elapsed,
        "mean_ms_per_image_at_batch_size": elapsed * 1000.0 / len(frame),
        "batch_size": args.batch_size,
        "warmup_iterations_excluded": args.warmup,
        "note": "Model loading and warm-up are excluded; image decode and preprocessing are included.",
    }
    output.with_suffix(".meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"Saved semantic embeddings to {output}")


if __name__ == "__main__":
    main()
