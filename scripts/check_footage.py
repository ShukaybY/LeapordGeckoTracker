#!/usr/bin/env python3
"""
check_footage.py
=================
Quick QC pass on short test clips BEFORE committing to a long recording
session (e.g. an overnight continuous-recording run for the hide-entry
dataset). Point it at one clip or a folder of clips and it will:

  1. Extract frames at a fixed rate (default 1 fps)
  2. Score every extracted frame for brightness, blurriness, and
     potential IR/glare hotspots
  3. Flag frames that fail those checks
  4. Build a contact-sheet image (a grid of thumbnails) per clip so you
     can eyeball framing/exposure/zone coverage at a glance
  5. Write a CSV report with per-frame metrics + flags, and print a
     console summary with a pass/fail verdict per clip

Usage
-----
    python3 check_footage.py --input path/to/clip.mp4
    python3 check_footage.py --input path/to/clips_folder --output qc_out
    python3 check_footage.py --input clip.mp4 --fps 2 --blur-threshold 80

Output layout (default --output ./qc_output)
----------------------------------------------
    qc_output/
      <clip_name>/
        frames/              # extracted frames as jpg
        contact_sheet.jpg    # grid of thumbnails with flags overlaid
        report.csv           # per-frame metrics
      summary.csv             # one row per clip, aggregate stats

Notes on the metrics (READ BEFORE TRUSTING THE DEFAULTS)
----------------------------------------------------------
- Blur score = variance of the Laplacian of the grayscale frame. Lower
  = blurrier. There is no universal "good" number — it depends on
  resolution and scene detail. The default threshold (100) is a common
  starting point for ~1080p daylight footage, but IR night frames are
  naturally flatter/noisier. Run this once on footage you already know
  is sharp vs. footage you know is blurry, look at the numbers it
  prints, and adjust --blur-threshold to match your own camera.
- Brightness = mean pixel value on a 0-255 grayscale scale. IR night
  footage will run darker overall than daylight footage — don't expect
  one threshold pair to be right for both. Consider running this
  separately on a daytime clip and a night/IR clip and comparing.
- Glare/hotspot flag = percentage of near-pure-white pixels (>=250).
  This is a rough proxy for IR reflecting off tank glass/plastic, not
  a real glare detector. Treat it as "worth a second look," not gospel.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def find_clips(input_path: Path):
    """Return a sorted list of video files from a file or directory input."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        clips = sorted(
            p for p in input_path.iterdir()
            if p.suffix.lower() in VIDEO_EXTENSIONS
        )
        return clips
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def score_frame(frame_bgr, glare_threshold=250, glare_pct_flag=2.0):
    """Compute brightness, blur, and glare metrics for one BGR frame."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    brightness = float(np.mean(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hot_pixels = np.count_nonzero(gray >= glare_threshold)
    glare_pct = 100.0 * hot_pixels / gray.size

    return {
        "brightness": round(brightness, 2),
        "blur_score": round(blur_score, 2),
        "glare_pct": round(glare_pct, 2),
    }


def flag_frame(metrics, dark_thresh, bright_thresh, blur_thresh, glare_pct_flag):
    """Turn raw metrics into human-readable flags."""
    flags = []
    if metrics["brightness"] < dark_thresh:
        flags.append("DARK")
    if metrics["brightness"] > bright_thresh:
        flags.append("OVEREXPOSED")
    if metrics["blur_score"] < blur_thresh:
        flags.append("BLURRY")
    if metrics["glare_pct"] > glare_pct_flag:
        flags.append("POSSIBLE_GLARE")
    return flags


def extract_frames(clip_path: Path, out_dir: Path, target_fps: float,
                    dark_thresh, bright_thresh, blur_thresh, glare_pct_flag):
    """Extract frames at target_fps, score them, save jpgs, return rows."""
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {clip_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0  # fallback if unreadable
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / video_fps if video_fps else 0

    frame_interval = max(int(round(video_fps / target_fps)), 1)

    rows = []
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp_sec = frame_idx / video_fps
            metrics = score_frame(frame, glare_pct_flag=glare_pct_flag)
            flags = flag_frame(metrics, dark_thresh, bright_thresh,
                                blur_thresh, glare_pct_flag)

            fname = f"frame_{saved_idx:04d}_t{timestamp_sec:07.2f}s.jpg"
            cv2.imwrite(str(frames_dir / fname), frame)

            rows.append({
                "clip": clip_path.name,
                "frame_file": fname,
                "timestamp_sec": round(timestamp_sec, 2),
                **metrics,
                "flags": ";".join(flags) if flags else "",
            })
            saved_idx += 1

        frame_idx += 1

    cap.release()

    return rows, {
        "video_fps": round(video_fps, 2),
        "total_frames": total_frames,
        "duration_sec": round(duration_sec, 2),
        "frames_extracted": saved_idx,
    }


def build_contact_sheet(frames_dir: Path, rows, out_path: Path,
                         max_thumbs=36, thumb_w=240):
    """Build a grid contact sheet from extracted frames, with flags
    overlaid in red text on flagged thumbnails. Samples evenly if there
    are more frames than max_thumbs will comfortably fit."""
    if not rows:
        return

    # Evenly sample down to max_thumbs if needed
    if len(rows) > max_thumbs:
        idxs = np.linspace(0, len(rows) - 1, max_thumbs).astype(int)
        sampled = [rows[i] for i in idxs]
    else:
        sampled = rows

    cols = min(6, len(sampled))
    rows_needed = int(np.ceil(len(sampled) / cols))

    # Load first image to get aspect ratio
    first_img = Image.open(frames_dir / sampled[0]["frame_file"])
    aspect = first_img.height / first_img.width
    thumb_h = int(thumb_w * aspect)

    label_h = 34  # space under each thumb for timestamp/flags text
    sheet_w = cols * thumb_w
    sheet_h = rows_needed * (thumb_h + label_h)

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for i, row in enumerate(sampled):
        img = Image.open(frames_dir / row["frame_file"]).resize((thumb_w, thumb_h))
        col_i = i % cols
        row_i = i // cols
        x = col_i * thumb_w
        y = row_i * (thumb_h + label_h)
        sheet.paste(img, (x, y))

        label = f"t={row['timestamp_sec']}s"
        flag_text = row["flags"] if row["flags"] else "ok"
        text_color = (255, 80, 80) if row["flags"] else (120, 220, 120)

        draw.rectangle([x, y + thumb_h, x + thumb_w, y + thumb_h + label_h],
                        fill=(20, 20, 20))
        draw.text((x + 4, y + thumb_h + 2), label, fill=(200, 200, 200), font=font)
        draw.text((x + 4, y + thumb_h + 17), flag_text, fill=text_color, font=font)

    sheet.save(out_path, quality=90)


def summarize_clip(clip_name, rows, video_meta):
    total = len(rows)
    flagged = [r for r in rows if r["flags"]]
    dark = sum(1 for r in rows if "DARK" in r["flags"])
    overexposed = sum(1 for r in rows if "OVEREXPOSED" in r["flags"])
    blurry = sum(1 for r in rows if "BLURRY" in r["flags"])
    glare = sum(1 for r in rows if "POSSIBLE_GLARE" in r["flags"])

    avg_brightness = round(np.mean([r["brightness"] for r in rows]), 2) if rows else 0
    avg_blur = round(np.mean([r["blur_score"] for r in rows]), 2) if rows else 0

    flagged_pct = 100 * len(flagged) / total if total else 0
    verdict = "REVIEW" if flagged_pct > 25 else "OK"

    return {
        "clip": clip_name,
        "duration_sec": video_meta["duration_sec"],
        "frames_extracted": video_meta["frames_extracted"],
        "avg_brightness": avg_brightness,
        "avg_blur_score": avg_blur,
        "pct_flagged": round(flagged_pct, 1),
        "dark_frames": dark,
        "overexposed_frames": overexposed,
        "blurry_frames": blurry,
        "possible_glare_frames": glare,
        "verdict": verdict,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True,
                         help="Path to a single clip or a folder of clips")
    parser.add_argument("--output", default="qc_output",
                         help="Output directory (default: qc_output)")
    parser.add_argument("--fps", type=float, default=1.0,
                         help="Frame extraction rate in fps (default: 1.0)")
    parser.add_argument("--dark-threshold", type=float, default=40.0,
                         help="Brightness below this = flagged DARK (0-255 scale, default: 40)")
    parser.add_argument("--bright-threshold", type=float, default=220.0,
                         help="Brightness above this = flagged OVEREXPOSED (default: 220)")
    parser.add_argument("--blur-threshold", type=float, default=100.0,
                         help="Laplacian variance below this = flagged BLURRY (default: 100)")
    parser.add_argument("--glare-pct-flag", type=float, default=2.0,
                         help="Pct of near-white pixels above which = POSSIBLE_GLARE (default: 2.0)")
    parser.add_argument("--max-thumbs", type=int, default=36,
                         help="Max thumbnails per contact sheet (default: 36)")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        clips = find_clips(input_path)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    if not clips:
        print(f"No video files found in {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(clips)} clip(s) to check.\n")

    clip_summaries = []

    for clip_path in clips:
        clip_out_dir = output_root / clip_path.stem
        print(f"--- Processing {clip_path.name} ---")

        try:
            rows, video_meta = extract_frames(
                clip_path, clip_out_dir, args.fps,
                args.dark_threshold, args.bright_threshold,
                args.blur_threshold, args.glare_pct_flag,
            )
        except IOError as e:
            print(f"  ERROR: {e}")
            continue

        # Per-clip CSV
        report_path = clip_out_dir / "report.csv"
        with open(report_path, "w", newline="") as f:
            fieldnames = ["clip", "frame_file", "timestamp_sec", "brightness",
                          "blur_score", "glare_pct", "flags"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        # Contact sheet
        sheet_path = clip_out_dir / "contact_sheet.jpg"
        build_contact_sheet(clip_out_dir / "frames", rows, sheet_path,
                             max_thumbs=args.max_thumbs)

        summary = summarize_clip(clip_path.name, rows, video_meta)
        clip_summaries.append(summary)

        print(f"  duration: {summary['duration_sec']}s | "
              f"frames extracted: {summary['frames_extracted']} | "
              f"avg brightness: {summary['avg_brightness']} | "
              f"avg blur score: {summary['avg_blur_score']}")
        print(f"  flagged: {summary['pct_flagged']}% "
              f"(dark={summary['dark_frames']}, overexposed={summary['overexposed_frames']}, "
              f"blurry={summary['blurry_frames']}, glare={summary['possible_glare_frames']})")
        print(f"  verdict: {summary['verdict']}")
        print(f"  contact sheet: {sheet_path}")
        print(f"  csv report:    {report_path}\n")

    # Overall summary CSV
    if clip_summaries:
        summary_path = output_root / "summary.csv"
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(clip_summaries[0].keys()))
            writer.writeheader()
            writer.writerows(clip_summaries)
        print(f"=== Summary across {len(clip_summaries)} clip(s) written to {summary_path} ===")

        review_needed = [s["clip"] for s in clip_summaries if s["verdict"] == "REVIEW"]
        if review_needed:
            print(f"Clips flagged for review (>25% of frames flagged): {', '.join(review_needed)}")
        else:
            print("All clips passed the quick QC pass.")


if __name__ == "__main__":
    main()