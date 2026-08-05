#!/usr/bin/env python3
"""
resize_dataset_images.py
=========================
Shrinks the images in a packaged YOLO dataset (images/train, images/val)
before uploading to Colab.

Why this is safe: YOLO training resizes every image down to imgsz (640 by
default) before the model ever sees it, so keeping full 4MP camera-
resolution images provides zero training benefit while costing enormously
in upload time. And since YOLO label files store box coordinates
NORMALIZED (0-1, relative to image width/height) rather than raw pixels,
resizing images doesn't invalidate the existing label .txt files at all -
no coordinates need recalculating, nothing else in the dataset changes.

Usage
-----
    python3 resize_dataset_images.py --dataset /path/to/MLgecko --max-dim 1280

This overwrites images IN PLACE in images/train and images/val. If you want
to keep full-resolution originals around, copy the dataset folder first.
"""

import argparse
from pathlib import Path

from PIL import Image


def resize_folder(folder: Path, max_dim: int, quality: int):
    image_files = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg"))
    total_before = 0
    total_after = 0

    for i, img_path in enumerate(image_files, 1):
        total_before += img_path.stat().st_size

        img = Image.open(img_path)
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            img = img.resize(new_size, Image.LANCZOS)

        img.save(img_path, "JPEG", quality=quality, optimize=True)
        total_after += img_path.stat().st_size

        if i % 100 == 0:
            print(f"  {i}/{len(image_files)} done")

    return len(image_files), total_before, total_after


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Path to the packaged dataset folder")
    parser.add_argument("--max-dim", type=int, default=1280,
                         help="Max width/height in pixels (default: 1280)")
    parser.add_argument("--quality", type=int, default=90, help="JPEG quality (default: 90)")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    total_files = 0
    total_before = 0
    total_after = 0

    for split in ("train", "val"):
        folder = dataset / "images" / split
        if not folder.exists():
            print(f"WARNING: {folder} not found, skipping")
            continue
        print(f"Resizing {folder}...")
        n, before, after = resize_folder(folder, args.max_dim, args.quality)
        total_files += n
        total_before += before
        total_after += after

    print(f"\nResized {total_files} images.")
    print(f"Before: {total_before / 1e6:.1f} MB")
    print(f"After:  {total_after / 1e6:.1f} MB")
    if total_before:
        print(f"Reduction: {(1 - total_after / total_before) * 100:.0f}%")


if __name__ == "__main__":
    main()