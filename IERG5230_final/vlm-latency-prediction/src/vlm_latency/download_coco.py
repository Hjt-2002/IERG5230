from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm


# The official COCO download page publishes this endpoint over HTTP.
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    if target.exists():
        print(f"Archive already exists: {target}")
        return
    existing = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        resumed = existing > 0 and response.status == 206
        if existing > 0 and not resumed:
            print("Server did not honor Range; restarting download")
            existing = 0
        remaining = int(response.headers.get("Content-Length", "0"))
        total = existing + remaining if resumed else remaining
        mode = "ab" if resumed else "wb"
        with partial.open(mode) as output, tqdm(
            total=total or None,
            initial=existing,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=target.name,
            mininterval=0.5,
        ) as bar:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                bar.update(len(chunk))
    partial.replace(target)


def extract(archive: Path, output_dir: Path) -> Path:
    image_dir = output_dir / "val2017"
    if image_dir.exists() and len(list(image_dir.glob("*.jpg"))) >= 5000:
        print(f"COCO val2017 already extracted: {image_dir}")
        return image_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive} -> {output_dir}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(output_dir)
    return image_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download official COCO 2017 validation images.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--url", default=COCO_VAL_URL)
    parser.add_argument("--remove-archive", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    archive = output_dir / "val2017.zip"
    download(args.url, archive)
    image_dir = extract(archive, output_dir)
    count = sum(1 for _ in image_dir.glob("*.jpg"))
    print(f"Ready: {count} images in {image_dir}")
    if args.remove_archive:
        archive.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

