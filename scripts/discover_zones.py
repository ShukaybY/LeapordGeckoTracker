#!/usr/bin/env python3
"""
discover_zones.py
==================
Since the camera is permanently mounted, the water dish and all 4 hide
entrances sit in almost the same pixel location across nearly every frame.
Rather than manually pixel-hunting coordinates in an image editor, this
runs your trained model across a batch of frames and lets the DETECTIONS
themselves reveal where the zones are - clustering repeated detections of
the same real-world object into a single fixed zone rectangle.

Usage
-----
    python3 discover_zones.py --frames-dir ~/gecko-project/frames \
        --model ~/gecko-project/models/best.pt --sample-every 5

Expect roughly 4 hide_entrance clusters and 1 water_dish cluster. If you
get a different count, re-run with a different --cluster-distance-frac -
too small over-splits one real zone into two, too large merges two real
zones into one.

Output
------
    zones.json           - each cluster's bounding box + detection count
    zones_reference.jpg  - one frame with all discovered zones drawn on it,
                            labeled by cluster ID, so you can visually match
                            each cluster to a real hide and rename it
"""

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


def cluster_detections(detections, distance_threshold):
    """Greedy clustering: each detection joins the nearest existing cluster
    if within distance_threshold of that cluster's running centroid,
    otherwise starts a new cluster.

    detections: list of (cx, cy, x1, y1, x2, y2)
    """
    clusters = []

    for det in detections:
        cx, cy = det[0], det[1]
        best_cluster = None
        best_dist = None

        for cluster in clusters:
            centroid_x = sum(p[0] for p in cluster["points"]) / len(cluster["points"])
            centroid_y = sum(p[1] for p in cluster["points"]) / len(cluster["points"])
            dist = ((cx - centroid_x) ** 2 + (cy - centroid_y) ** 2) ** 0.5
            if dist <= distance_threshold and (best_dist is None or dist < best_dist):
                best_dist = dist
                best_cluster = cluster

        if best_cluster is not None:
            best_cluster["points"].append((cx, cy))
            best_cluster["boxes"].append(det[2:])
        else:
            clusters.append({"points": [(cx, cy)], "boxes": [det[2:]]})

    return clusters


def cluster_bbox(cluster, margin_frac=0.15):
    """Union of all boxes in a cluster, expanded by a margin fraction -
    a little slack around the tightest fit, since detections jitter
    slightly frame to frame even for a perfectly static object."""
    xs1 = [b[0] for b in cluster["boxes"]]
    ys1 = [b[1] for b in cluster["boxes"]]
    xs2 = [b[2] for b in cluster["boxes"]]
    ys2 = [b[3] for b in cluster["boxes"]]

    x1, y1, x2, y2 = min(xs1), min(ys1), max(xs2), max(ys2)
    w, h = x2 - x1, y2 - y1
    mx, my = w * margin_frac, h * margin_frac

    return (x1 - mx, y1 - my, x2 + mx, y2 + my)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames-dir", required=True, help="Folder of frames to scan (recursive)")
    parser.add_argument("--model", required=True, help="Path to best.pt")
    parser.add_argument("--sample-every", type=int, default=5,
                         help="Only run inference on every Nth frame found (default: 5, for speed)")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold (default: 0.5)")
    parser.add_argument("--cluster-distance-frac", type=float, default=0.05,
                         help="Clustering distance as a fraction of image width (default: 0.05)")
    parser.add_argument("--output", default="zones.json", help="Output zones file")
    parser.add_argument("--reference-image", default="zones_reference.jpg",
                         help="Output annotated reference image")
    args = parser.parse_args()

    frames_dir = Path(args.frames_dir)
    all_frames = sorted(frames_dir.rglob("*.jpg"))
    sampled_frames = all_frames[::args.sample_every]

    print(f"Found {len(all_frames)} frames, sampling {len(sampled_frames)} "
          f"(every {args.sample_every}th).")

    if not sampled_frames:
        print("No frames found - check --frames-dir.")
        return

    model = YOLO(args.model)
    class_names = model.names

    hide_detections = []
    water_detections = []
    img_w = None

    for i, frame_path in enumerate(sampled_frames, 1):
        results = model.predict(str(frame_path), conf=args.conf, verbose=False)
        r = results[0]

        if img_w is None:
            img_h, img_w = r.orig_shape

        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = class_names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

            if label == "hide_entrance":
                hide_detections.append((cx, cy, x1, y1, x2, y2))
            elif label == "water_dish":
                water_detections.append((cx, cy, x1, y1, x2, y2))

        if i % 50 == 0:
            print(f"  {i}/{len(sampled_frames)} frames processed")

    print(f"\nCollected {len(hide_detections)} hide_entrance detections, "
          f"{len(water_detections)} water_dish detections.")

    cluster_distance = args.cluster_distance_frac * img_w

    hide_clusters = cluster_detections(hide_detections, cluster_distance)
    water_clusters = cluster_detections(water_detections, cluster_distance)

    print(f"\nFound {len(hide_clusters)} hide_entrance cluster(s) "
          f"(expected 4 - if this isn't 4, adjust --cluster-distance-frac and re-run)")
    print(f"Found {len(water_clusters)} water_dish cluster(s) (expected 1)")

    zones = {}
    ref_frame = cv2.imread(str(sampled_frames[0]))
    colors = [(0, 165, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    zone_id = 0

    for cluster in hide_clusters:
        box = cluster_bbox(cluster)
        key = f"hide_entrance_{zone_id}"
        zones[key] = {"type": "hide_entrance", "box": list(box), "n_detections": len(cluster["points"])}
        color = colors[zone_id % len(colors)]
        cv2.rectangle(ref_frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
        cv2.putText(ref_frame, key, (int(box[0]), max(15, int(box[1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        zone_id += 1

    for cluster in water_clusters:
        box = cluster_bbox(cluster)
        key = f"water_dish_{zone_id}"
        zones[key] = {"type": "water_dish", "box": list(box), "n_detections": len(cluster["points"])}
        color = (255, 255, 255)
        cv2.rectangle(ref_frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
        cv2.putText(ref_frame, key, (int(box[0]), max(15, int(box[1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        zone_id += 1

    cv2.imwrite(args.reference_image, ref_frame)
    with open(args.output, "w") as f:
        json.dump(zones, f, indent=2)

    print(f"\nWrote {args.output}")
    print(f"Wrote {args.reference_image} - open this and check the zone boxes visually.")
    print("\nNext: rename each zone key in the JSON to something meaningful, e.g.")
    print('  "hide_entrance_0" -> "hide_humid", "hide_entrance_1" -> "hide_cool", etc.')


if __name__ == "__main__":
    main()