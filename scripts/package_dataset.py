#!/usr/bin/env python3
"""
package_dataset.py
===================
Takes a Label Studio "YOLO with Images" export and turns it into the folder
layout Ultralytics expects for training, with a train/val split that's
aware of clips - not just individual frames.

Why clip-aware matters: your frames were extracted 2 seconds apart from the
same short clips, so consecutive frames from one clip look nearly identical.
A naive random split (frame-by-frame) could put near-duplicate frames from
the SAME clip on both sides of the train/val boundary - the model would
then get evaluated on frames that are practically the same as ones it
trained on, making validation accuracy look better than it really is. This
script groups every frame by its source clip first, then splits whole
clips between train and val, so no clip is ever split across both.

It also stratifies by behavior (entering/exiting/walking/drinking, parsed
from each clip's filename) so val isn't accidentally missing an entire
behavior just by bad luck of the shuffle.

Usage
-----
    python3 package_dataset.py --input path/to/unzipped/export --output dataset

Output layout (default --output ./dataset)
---------------------------------------------
    dataset/
      images/train/  images/val/
      labels/train/  labels/val/
      data.yaml
"""

import argparse
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_classes(input_dir: Path):
    classes_file = input_dir / "classes.txt"
    if not classes_file.exists():
        print(f"ERROR: {classes_file} not found.", file=sys.stderr)
        sys.exit(1)
    with open(classes_file) as f:
        classes = [line.strip() for line in f if line.strip()]
    return classes


def parse_clip_id(image_stem: str):
    """Given a filename stem like '0017d831__entering%2029_t0009.97s',
    strip the Label Studio hash prefix and the '_tNNNNs' timestamp suffix
    to recover the original clip identity, e.g. 'entering 29'.

    Returns (clip_id, behavior) - behavior is the first word, lowercased.
    If the pattern doesn't match (unexpected filename), falls back to
    treating the whole stem as its own single-frame 'clip' so nothing
    crashes, just isn't grouped.
    """
    after_hash = re.sub(r"^[0-9a-f]{8}__", "", image_stem)
    clip_encoded = re.sub(r"_t[\d.]+s$", "", after_hash)

    if clip_encoded == after_hash:
        return image_stem, "unknown"

    from urllib.parse import unquote
    clip_id = unquote(clip_encoded)

    behavior_match = re.match(r"^([A-Za-z]+)", clip_id)
    behavior = behavior_match.group(1).lower() if behavior_match else "unknown"

    return clip_id, behavior


def split_clips_by_behavior(clips_by_behavior, val_fraction, seed):
    """Shuffle and split clips within each behavior group so each behavior
    is proportionally represented in both train and val."""
    rng = random.Random(seed)
    train_clips = set()
    val_clips = set()

    for behavior, clip_ids in clips_by_behavior.items():
        clip_ids = sorted(clip_ids)
        rng.shuffle(clip_ids)

        n_val = max(1, round(len(clip_ids) * val_fraction)) if len(clip_ids) > 1 else 0
        val_for_behavior = clip_ids[:n_val]
        train_for_behavior = clip_ids[n_val:]

        val_clips.update(val_for_behavior)
        train_clips.update(train_for_behavior)

        print(f"  {behavior}: {len(clip_ids)} clip(s) -> "
              f"{len(train_for_behavior)} train / {len(val_for_behavior)} val")

    return train_clips, val_clips


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="Path to the unzipped Label Studio YOLO-with-images export")
    parser.add_argument("--output", default="dataset", help="Output folder (default: dataset)")
    parser.add_argument("--val-split", type=float, default=0.2,
                         help="Fraction of clips per behavior to use for validation (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the split")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    images_in = input_dir / "images"
    labels_in = input_dir / "labels"

    if not images_in.exists() or not labels_in.exists():
        print(f"ERROR: expected {images_in} and {labels_in} to exist.", file=sys.stderr)
        sys.exit(1)

    classes = read_classes(input_dir)
    print(f"Classes (index order matters): {list(enumerate(classes))}\n")

    image_files = sorted(p for p in images_in.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_files:
        print(f"ERROR: no images found in {images_in}", file=sys.stderr)
        sys.exit(1)

    clips_by_behavior = defaultdict(set)
    images_by_clip = defaultdict(list)
    unparsed = []

    for img_path in image_files:
        clip_id, behavior = parse_clip_id(img_path.stem)
        if behavior == "unknown":
            unparsed.append(img_path.name)
        clips_by_behavior[behavior].add(clip_id)
        images_by_clip[clip_id].append(img_path)

    if unparsed:
        print(f"WARNING: {len(unparsed)} file(s) didn't match the expected naming "
              f"pattern and were treated as their own single-frame clip:")
        for name in unparsed[:5]:
            print(f"    {name}")
        if len(unparsed) > 5:
            print(f"    ... and {len(unparsed) - 5} more")
        print()

    total_clips = sum(len(v) for v in clips_by_behavior.values())
    print(f"Found {len(image_files)} images across {total_clips} clips.\n")
    print("Splitting clips by behavior:")
    train_clips, val_clips = split_clips_by_behavior(clips_by_behavior, args.val_split, args.seed)
    print()

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def copy_clip_set(clip_set, split_name):
        n_images = 0
        n_missing_labels = 0
        for clip_id in clip_set:
            for img_path in images_by_clip[clip_id]:
                label_path = labels_in / (img_path.stem + ".txt")
                shutil.copy2(img_path, output_dir / "images" / split_name / img_path.name)
                if label_path.exists():
                    shutil.copy2(label_path, output_dir / "labels" / split_name / label_path.name)
                    n_images += 1
                else:
                    n_missing_labels += 1
                    print(f"    WARNING: no label file for {img_path.name}, "
                          f"image copied but skipping its label")
        return n_images, n_missing_labels

    print("Copying files...")
    train_n, train_missing = copy_clip_set(train_clips, "train")
    val_n, val_missing = copy_clip_set(val_clips, "val")

    print(f"\nTrain: {train_n} images ({len(train_clips)} clips)")
    print(f"Val:   {val_n} images ({len(val_clips)} clips)")
    if train_missing or val_missing:
        print(f"Missing labels: {train_missing + val_missing} (see warnings above)")

    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(classes)}\n")
        f.write("names:\n")
        for i, name in enumerate(classes):
            f.write(f"  {i}: {name}\n")

    print(f"\nWrote {yaml_path}")
    print(f"Dataset ready at: {output_dir.resolve()}")
    print("Zip this folder and upload it to Colab/Kaggle for training.")


if __name__ == "__main__":
    main()
