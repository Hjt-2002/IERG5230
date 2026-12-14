from __future__ import annotations

import io
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image


def _entropy(gray: np.ndarray) -> float:
    counts = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def _edge_density(gray: np.ndarray) -> float:
    image = gray.astype(np.float32) / 255.0
    dx = np.abs(np.diff(image, axis=1)).mean()
    dy = np.abs(np.diff(image, axis=0)).mean()
    return float((dx + dy) / 2.0)


def _colorfulness(rgb: np.ndarray) -> float:
    image = rgb.astype(np.float32)
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    std_root = math.sqrt(float(rg.std() ** 2 + yb.std() ** 2))
    mean_root = math.sqrt(float(rg.mean() ** 2 + yb.mean() ** 2))
    return float((std_root + 0.3 * mean_root) / 255.0)


def extract_image_features(image_bytes: bytes, thumbnail_size: int = 64) -> tuple[dict[str, float | int], Image.Image]:
    """Extract cheap, prediction-time features and return a decoded RGB image."""
    started = time.perf_counter_ns()
    with Image.open(io.BytesIO(image_bytes)) as opened:
        width, height = opened.size
        image = opened.convert("RGB")
    thumbnail = image.resize((thumbnail_size, thumbnail_size), Image.Resampling.BILINEAR)
    rgb = np.asarray(thumbnail, dtype=np.uint8)
    gray = np.asarray(thumbnail.convert("L"), dtype=np.uint8)
    pixel_count = width * height
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    features: dict[str, float | int] = {
        "width": int(width),
        "height": int(height),
        "pixel_count": int(pixel_count),
        "aspect_ratio": float(width / max(height, 1)),
        "file_bytes": int(len(image_bytes)),
        "bytes_per_pixel": float(len(image_bytes) / max(pixel_count, 1)),
        "brightness_mean": float(gray.mean() / 255.0),
        "brightness_std": float(gray.std() / 255.0),
        "entropy": _entropy(gray),
        "edge_density": _edge_density(gray),
        "colorfulness": _colorfulness(rgb),
        "feature_extract_ms": float(elapsed_ms),
    }
    return features, image


def read_image_features(path: Path) -> tuple[bytes, dict[str, float | int], Image.Image]:
    image_bytes = path.read_bytes()
    features, image = extract_image_features(image_bytes)
    return image_bytes, features, image

