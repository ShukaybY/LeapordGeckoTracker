#!/usr/bin/env python3
"""
create_demo_video.py
=====================
Runs the trained model on every frame of ONE clip and saves an annotated
output video - YOLO detection boxes drawn via Ultralytics' own plotting,
plus the pipeline's live confirmed behavior state overlaid as text.

This is a documentation/portfolio asset, not part of the core logging
pipeline (see monitor_behavior.py for that). It visually demonstrates the
same zone-overlap + smoothing logic working continuously across a full
clip, rather than a single lucky screenshot.

Usage
-----
    python3 create_demo_video.py \
        --input "raw_clips/entering/Entering 10.mp4" \
        --model models/best.pt --zones zones.json --output demo_entering10.mp4

Runs fine headless on the VM (no display needed to write a video file) -
scp the output back to your Mac afterward to actually watch it.
"""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2
from ultralytics import YOLO


def box_overlap_area(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    return iw * ih


def determine_raw_state(lizard_box, zones, overlap_threshold=0.3):
    if lizard_box is None:
        return "no_lizard"
    lx1, ly1, lx2, ly2 = lizard_box
    lizard_area = max(1, (lx2 - lx1) * (ly2 - ly1))
    best_zone = None
    best_overlap_frac = 0.0
    for zone_name, zone_data in zones.items():
        overlap = box_overlap_area(lizard_box, zone_data["box"])
        frac = overlap / lizard_area
        if frac > best_overlap_frac:
            best_overlap_frac = frac
            best_zone = zone_name
    if best_zone is not None and best_overlap_frac >= overlap_threshold:
        return f"at_{best_zone}"
    return "walking"


def get_best_lizard_box(result, model_names):
    best_box = None
    best_conf = 0.0
    for box in result.boxes:
        cls_id = int(box.cls[0])
        if model_names[cls_id] != "lizard":
            continue
        conf = float(box.conf[0])
        if conf > best_conf:
            best_conf = conf
            best_box = tuple(box.xyxy[0].tolist())
    return best_box


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="A single clip to annotate")
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--zones", required=True, help="Path to zones.json")
    parser.add_argument("--output", default="demo_output.mp4", help="Output video path")
    parser.add_argument("--window-size", type=int, default=15)
    parser.add_argument("--min-agree", type=int, default=10)
    parser.add_argument("--overlap-threshold", type=float, default=0.3)
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()

    input_path = Path(args.input)
    with open(args.zones) as f:
        zones = json.load(f)

    print(f"Loading model from {args.model}...")
    model = YOLO(args.model)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"ERROR: could not open {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    window = deque(maxlen=args.window_size)
    confirmed_state = "starting..."
    frame_idx = 0

    print(f"Processing {input_path.name} ({width}x{height} @ {fps:.1f}fps)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=args.conf, verbose=False)
        r = results[0]

        # Ultralytics' own plotting - draws every detected box, label, confidence
        annotated = r.plot()

        lizard_box = get_best_lizard_box(r, model.names)
        raw_state = determine_raw_state(lizard_box, zones, args.overlap_threshold)
        window.append(raw_state)

        if len(window) == args.window_size:
            counts = {}
            for s in window:
                counts[s] = counts.get(s, 0) + 1
            majority_state, majority_count = max(counts.items(), key=lambda kv: kv[1])
            if majority_count >= args.min_agree:
                confirmed_state = majority_state

        # Overlay the live confirmed state, top-left, on a dark background
        # strip so it stays readable regardless of what's behind it
        label = f"STATE: {confirmed_state}"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(annotated, (10, 10), (20 + text_w, 20 + text_h + 10), (0, 0, 0), -1)
        cv2.putText(annotated, label, (15, 15 + text_h), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255), 2)

        out.write(annotated)

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"  {frame_idx} frames processed")

    cap.release()
    out.release()
    print(f"\nDone. {frame_idx} frames written to {args.output}")


if __name__ == "__main__":
    main()