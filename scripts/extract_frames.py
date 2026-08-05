#!/usr/bin/env python3
"""
extract_frames.py
==================
Extract frames from behavior clips for LABELING in Label Studio.

This is deliberately different from check_footage.py's 1fps QC extraction.
A gecko barely changes pose frame-to-frame, so sampling densely just
produces a pile of near-duplicate images that cost labeling time without
adding real variety to the dataset. This samples sparsely instead - one
frame every few seconds - to get frames that actually look different from
each other.

Usage
-----
    # A whole behavior folder at once (auto-tags output with the folder name)
    python3 extract_frames.py --input raw_clips/entering --output frames

    # A single clip
    python3 extract_frames.py --input raw_clips/entering/entering_1.mp4 --output frames --behavior entering

    # Denser sampling for brief, fast events (e.g. entering/exiting)
    python3 extract_frames.py --input raw_clips/entering --output frames --interval-sec 2

Run once per behavior folder (entering, exiting, walking, drinking) - each
run appends to the same manifest.csv so you end up with one combined log.

Output layout (default --output ./frames)
-------------------------------------------
    frames/
      <behavior>/
        <clip_stem>_t<timestamp>s.jpg
      manifest.csv   # one row per extracted frame across all runs:
                      # clip, behavior, timestamp_sec, frame_file

Short clips
-----------
If a clip is shorter than --interval-sec (common for exiting - those events
are quick), it still gets one frame, taken from the middle of the clip,
rather than being skipped entirely. You don't want to lose an entire brief
event just because it didn't last as long as the sampling interval.
"""

import argparse
import csv
from pathlib import Path

import cv2

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def find_clips(input_path: Path):
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def extract_from_clip(clip_path: Path, out_dir: Path, interval_sec: float, behavior: str):
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {clip_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / video_fps if video_fps else 0

    rows = []

    if duration_sec <= interval_sec:
        # Short clip: grab one frame from the middle rather than skipping it
        target_frame = total_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if ret:
            timestamp = target_frame / video_fps
            fname = f"{clip_path.stem}_t{timestamp:07.2f}s.jpg"
            cv2.imwrite(str(out_dir / fname), frame)
            rows.append({"clip": clip_path.name, "behavior": behavior,
                         "timestamp_sec": round(timestamp, 2), "frame_file": fname})
        cap.release()
        return rows

    frame_interval = max(int(round(video_fps * interval_sec)), 1)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / video_fps
            fname = f"{clip_path.stem}_t{timestamp:07.2f}s.jpg"
            cv2.imwrite(str(out_dir / fname), frame)
            rows.append({"clip": clip_path.name, "behavior": behavior,
                         "timestamp_sec": round(timestamp, 2), "frame_file": fname})
        frame_idx += 1

    cap.release()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="A single clip or a folder of clips")
    parser.add_argument("--output", default="frames", help="Output root folder (default: frames)")
    parser.add_argument("--interval-sec", type=float, default=4.0,
                         help="Seconds between extracted frames (default: 4.0)")
    parser.add_argument("--behavior", default=None,
                         help="Behavior label for naming/subfolder. Defaults to the input folder's name.")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_root = Path(args.output)

    try:
        clips = find_clips(input_path)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return

    if not clips:
        print(f"No video files found in {input_path}")
        return

    behavior = args.behavior or (input_path.name if input_path.is_dir() else "unlabeled")
    out_dir = output_root / behavior
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(clips)} clip(s). Behavior tag: '{behavior}'. Interval: {args.interval_sec}s\n")

    all_rows = []
    for clip_path in clips:
        try:
            rows = extract_from_clip(clip_path, out_dir, args.interval_sec, behavior)
        except IOError as e:
            print(f"  ERROR: {e}")
            continue
        print(f"{clip_path.name}: extracted {len(rows)} frame(s)")
        all_rows.extend(rows)

    manifest_path = output_root / "manifest.csv"
    write_header = not manifest_path.exists()
    with open(manifest_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["clip", "behavior", "timestamp_sec", "frame_file"])
        if write_header:
            writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nTotal frames extracted: {len(all_rows)}")
    print(f"Saved to: {out_dir}")
    print(f"Manifest: {manifest_path} (appended)")


if __name__ == "__main__":
    main()