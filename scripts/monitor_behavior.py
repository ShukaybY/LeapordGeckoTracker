#!/usr/bin/env python3
"""
monitor_behavior.py
====================
The core inference pipeline. Processes a video clip frame by frame, runs
the trained YOLO model, checks whether the lizard's detected box overlaps
any of the fixed zones (hides, water dish), smooths that over a rolling
window to avoid reacting to single-frame flickers, and logs every
CONFIRMED behavior change to SQLite.

Architecture note: this is designed for live RTSP ingestion - cv2's
VideoCapture takes an RTSP URL or a file path through the identical API,
so the exact same code that processes a recorded clip here would process
a live stream unchanged. It's demonstrated against recorded clips because
the deployed camera (Reolink E1, non-Pro) doesn't support RTSP.

What gets logged
-----------------
Not "entering" or "exiting" as directly-detected behaviors - those are
represented as STATE TRANSITIONS. When the lizard's confirmed state
changes from "walking" to "at_humid_hide", that transition IS the entry
event; the later transition back out is the exit. Every confirmed change
gets one row in the database, so durations and entry/exit pairs can be
reconstructed from consecutive rows.

Known v1 limitation: this can't distinguish "walking" from "briefly idle
but still visible" - both read as "lizard detected, not overlapping any
zone" -> state "walking". True idle (inside a hide) shows up as
"no_lizard" instead, since the camera genuinely can't see it.

Usage
-----
    python3 monitor_behavior.py \
        --input raw_clips/entering/Entering10.mp4 \
        --model models/best.pt \
        --zones zones.json \
        --db behavior_log.sqlite

    # Or process every clip in a folder:
    python3 monitor_behavior.py --input raw_clips/entering --model models/best.pt \
        --zones zones.json --db behavior_log.sqlite
"""

import argparse
import json
import sqlite3
import sys
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from ultralytics import YOLO

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def find_clips(input_path: Path):
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def load_zones(zones_path: Path):
    with open(zones_path) as f:
        return json.load(f)


def init_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS behavior_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            clip_filename TEXT NOT NULL,
            frame_index INTEGER NOT NULL,
            video_time_sec REAL NOT NULL,
            estimated_timestamp TEXT,
            previous_state TEXT,
            new_state TEXT NOT NULL,
            processed_at TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn


def box_overlap_area(box_a, box_b):
    """Intersection area of two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    return iw * ih


def determine_raw_state(lizard_box, zones, overlap_threshold=0.3):
    """What zone (if any) the lizard's box is mostly inside of, this frame.

    Tie-break for overlapping zones (e.g. water_dish/cool_hide in this
    project's actual zones.json): whichever zone contains the larger
    fraction of the lizard's box wins.
    """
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
    """From one frame's YOLO result, return the highest-confidence lizard
    box as (x1, y1, x2, y2), or None if no lizard was detected."""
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


def process_clip(clip_path, model, zones, conn, window_size, min_agree,
                  overlap_threshold, conf_threshold):
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        print(f"  ERROR: could not open {clip_path}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    # Best-effort wall-clock estimate: file's modification time as clip
    # start, since the Reolink SD-card workflow doesn't otherwise expose
    # a reliable per-frame timestamp to this script. video_time_sec (below)
    # is always accurate; estimated_timestamp is a convenience, not a
    # guarantee - note this if you rely on it for anything precise.
    clip_start = datetime.fromtimestamp(clip_path.stat().st_mtime)

    window = deque(maxlen=window_size)
    confirmed_state = None
    frame_idx = 0
    n_transitions = 0
    cursor = conn.cursor()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=conf_threshold, verbose=False)
        lizard_box = get_best_lizard_box(results[0], model.names)
        raw_state = determine_raw_state(lizard_box, zones, overlap_threshold)
        window.append(raw_state)

        video_time_sec = frame_idx / fps

        if len(window) == window_size:
            counts = {}
            for s in window:
                counts[s] = counts.get(s, 0) + 1
            majority_state, majority_count = max(counts.items(), key=lambda kv: kv[1])

            if majority_count >= min_agree and majority_state != confirmed_state:
                estimated_ts = clip_start + timedelta(seconds=video_time_sec)
                cursor.execute(
                    """INSERT INTO behavior_events
                       (clip_filename, frame_index, video_time_sec, estimated_timestamp,
                        previous_state, new_state, processed_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (clip_path.name, frame_idx, round(video_time_sec, 2),
                     estimated_ts.isoformat(), confirmed_state, majority_state,
                     datetime.now().isoformat()),
                )
                conn.commit()
                print(f"    [{video_time_sec:6.2f}s] {confirmed_state} -> {majority_state}")
                confirmed_state = majority_state
                n_transitions += 1

        frame_idx += 1

    cap.release()
    return n_transitions


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="A single clip or a folder of clips")
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--zones", required=True, help="Path to zones.json")
    parser.add_argument("--db", default="behavior_log.sqlite", help="SQLite database file")
    parser.add_argument("--window-size", type=int, default=15,
                         help="Rolling smoothing window size in frames (default: 15)")
    parser.add_argument("--min-agree", type=int, default=10,
                         help="Frames within the window that must agree to confirm a state "
                              "(default: 10)")
    parser.add_argument("--overlap-threshold", type=float, default=0.3,
                         help="Fraction of the lizard's box that must be inside a zone to "
                              "count as being at that zone (default: 0.3)")
    parser.add_argument("--conf", type=float, default=0.4,
                         help="YOLO detection confidence threshold (default: 0.4)")
    args = parser.parse_args()

    input_path = Path(args.input)
    try:
        clips = find_clips(input_path)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    if not clips:
        print(f"No video files found in {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading model from {args.model}...")
    model = YOLO(args.model)

    print(f"Loading zones from {args.zones}...")
    zones = load_zones(args.zones)
    print(f"  {len(zones)} zone(s): {list(zones.keys())}\n")

    conn = init_db(Path(args.db))

    print(f"Processing {len(clips)} clip(s)...\n")
    total_transitions = 0

    for clip_path in clips:
        print(f"  {clip_path.name}:")
        n = process_clip(clip_path, model, zones, conn, args.window_size,
                          args.min_agree, args.overlap_threshold, args.conf)
        if n == 0:
            print("    (no confirmed behavior changes)")
        total_transitions += n
        print()

    conn.close()
    print(f"Done. {total_transitions} confirmed behavior event(s) logged to {args.db}")


if __name__ == "__main__":
    main()