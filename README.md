# Leopard Gecko Activity Monitor

A computer vision pipeline that watches a leopard gecko's enclosure, detects the animal and its key environment zones with a fine-tuned YOLOv8 model, and turns raw detections into logged behavior events — hide entries/exits per hide, drinking, and general movement — using zone-overlap logic and temporal smoothing.

![Demo](docs/images/demo.gif)

*(Real inference output on a raw clip, with the live confirmed behavior state overlaid. Full-resolution version: `docs/images/demo_walking.mp4`.)*

---

## What it does

- Detects `lizard`, `water_dish`, and `hide_entrance` per frame with a YOLOv8n model fine-tuned on ~800 hand-labeled frames from the animal's own enclosure
- Automatically discovers the enclosure's fixed zones (4 hide entrances + water dish) by clustering repeated detections across many frames, rather than hand-measuring pixel coordinates
- Tracks the lizard's position against those zones frame by frame, and uses a rolling-window smoothing filter (10 of the last 15 frames must agree) to turn noisy per-frame detections into confirmed behavior state changes — filtering out single-frame flicker
- Logs every confirmed transition (e.g. `walking → at_humid_hide`) to SQLite, so the full behavior history of a clip — or a whole batch of clips — can be reconstructed and queried afterward

## Architecture: designed for live ingestion, demonstrated on recorded clips

The pipeline is built around `cv2.VideoCapture()`, which accepts an RTSP stream URL and a local video file through the identical API — meaning the exact same detection → zone-overlap → smoothing → logging code path that runs here on a recorded clip would run unmodified against a live camera feed.

It's demonstrated against recorded clips rather than a live stream because the deployed camera — a base-model Reolink E1 (not the Pro/Zoom variants) — turned out not to support RTSP, ONVIF, or even a direct HTTP API, a limitation confirmed only after purchase. The practical workaround: the camera's motion-triggered SD card recording is periodically pulled, transferred, and processed as video files through the same pipeline a live feed would use. This is a real hardware constraint honestly reflected in the system's design, not a shortcut in the architecture itself.

## Tech stack

| Component | Tool |
|---|---|
| Object detection | YOLOv8 (Ultralytics), fine-tuned from pretrained weights |
| Training | Google Colab (free T4 GPU) |
| Labeling | Label Studio (self-hosted, Docker) |
| Inference / pipeline runtime | Python, OpenCV, SQLite |
| Infrastructure | Proxmox VE homelab, Ubuntu Server VM, Tailscale VPN |
| Camera | Reolink E1 (4MP, IR night vision, SD card storage) |

---

## Pipeline walkthrough

### 1. Footage QC
Before committing to long recording sessions, a custom QC script (`check_footage.py`) samples clips at 1fps and flags frames for brightness, blur, and IR glare issues, producing a contact sheet for a quick visual pass.

![QC contact sheet](docs/images/contact_sheet.jpg)

### 2. Labeling
~800 frames extracted from motion-triggered clips (sampled every 2-5 seconds to avoid near-duplicate frames) were hand-labeled in Label Studio across three classes: `lizard`, `water_dish`, `hide_entrance`.

### 3. Zone discovery
Since the camera is permanently mounted, the water dish and all 4 hide entrances sit in nearly the same pixel location across almost every frame. Rather than manually measuring coordinates, a script runs the trained model across a batch of frames and clusters repeated detections of the same object into a single fixed zone — the image below shows the 5 zones it discovered this way, color-coded and ready to name.

![Discovered zones](docs/images/zones_reference.jpg)

### 4. Training
YOLOv8n (nano) was fine-tuned from pretrained weights for 100 epochs on a T4 GPU via Colab — nano was chosen deliberately: with under 600 training images and only 3 classes, a larger model risks overfitting, and a smaller model also means faster CPU-only inference later on the deployment VM.

![Training summary](docs/images/Colab_final_training_summary.png)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **all** | 0.925 | 0.933 | 0.935 | 0.748 |
| hide_entrance | 0.963 | 0.973 | 0.992 | 0.927 |
| lizard | 0.815 | 0.827 | 0.818 | 0.328 |
| water_dish | 0.996 | 1.000 | 0.995 | 0.989 |

`hide_entrance` and `water_dish` are detected near-perfectly — they're rigid, fixed-position objects reinforced in nearly every training image. `lizard` is a harder problem (constantly varying pose, and box-tightness naturally suffers versus a fixed-shape object), but mAP50 of 0.818 makes it reliable enough to drive the zone-overlap logic in practice.

### 5. Inference sanity check
A single-frame detection check on a night-IR val image, run before moving on to full-clip processing — all 3 classes detected correctly in one pass:

![Detection sanity check](docs/images/Cell_6_sanity_check.png)

### 6. Behavior monitoring
`monitor_behavior.py` ties it together: per-frame YOLO detection → zone-overlap check against the discovered zones → rolling-window smoothing → confirmed transitions logged to SQLite. Terminal output from a real run, showing the system correctly tracking multiple state changes across several clips:

![Monitoring terminal output](docs/images/Terminal_output_behavior.png)

Aggregate behavior counts across a full batch of processed clips:

![SQLite summary](docs/images/SQLite_summary.png)

| Confirmed state | Count |
|---|---|
| walking | 88 |
| no_lizard | 48 |
| at_hot_hide_right | 39 |
| at_hot_hide_left | 32 |
| at_humid_hide | 28 |
| at_water_dish | 18 |
| at_cool_hide | 12 |

`no_lizard` appearing regularly is expected, not a gap — once the lizard is fully inside a hide, there's genuinely no visible lizard box to track, so the natural sequence is `walking → at_hide (entry) → no_lizard (fully hidden) → at_hide (exit) → walking`.

---

## Known limitations (v1)

- **No live stream.** Covered above — architectural constraint of the specific camera unit, not the code.
- **"Walking" and "briefly idle but visible" aren't distinguished.** Both read as "lizard detected, not overlapping any zone." True idle (inside a hide) shows up as `no_lizard` instead.
- **Hunting/stalking behavior is out of scope for v1**, deferred to a future pass once enough feeding-triggered footage accumulates.
- **Zone coordinates are specific to the current tank layout and camera mount.** A tank upgrade or remount requires re-running zone discovery.

## Roadmap

The enclosure is being upgraded, which will mean fresh data collection and a cleaner, more separated hide layout for v2 — a natural point to also add the drinking/hunting classes more thoroughly, revisit lizard-class mAP50-95 with a larger and more pose-varied dataset, and reconsider whether push alerts (via self-hosted ntfy) are worth adding once the core detection is solid on the new layout.

---

## Project structure

```
gecko-project/
├── raw_clips/              # Motion-triggered clips, sorted by behavior
│   ├── entering/
│   ├── exiting/
│   ├── walking/
│   └── drinking/
├── frames/                 # Extracted frames for labeling
├── dataset/                # Packaged YOLO-format train/val split
├── models/
│   └── best.pt              # Trained weights
├── scripts/
│   ├── check_footage.py         # QC pass on new footage before long recording sessions
│   ├── extract_frames.py        # Pulls labeling frames from clips at a low sample rate
│   ├── apply_static_zones.py    # Pre-fills fixed-position boxes as Label Studio predictions
│   ├── package_dataset.py       # Builds clip-aware train/val split + data.yaml
│   ├── resize_dataset_images.py # Shrinks images for upload (labels stay valid - normalized coords)
│   ├── discover_zones.py        # Clusters detections into fixed zone coordinates
│   ├── monitor_behavior.py      # Core pipeline: detection -> zones -> smoothing -> SQLite
│   └── create_demo_video.py     # Annotated output video for documentation
├── zones.json               # Discovered + named zone coordinates
└── behavior_log.sqlite      # Logged behavior events
```

## Setup & usage

```bash
# Environment
python3 -m venv gecko-env
source gecko-env/bin/activate
pip install ultralytics opencv-python numpy pillow requests

# Run the core pipeline against a clip or folder of clips
python3 scripts/monitor_behavior.py \
  --input raw_clips/entering \
  --model models/best.pt \
  --zones zones.json \
  --db behavior_log.sqlite

# Query the results
sqlite3 behavior_log.sqlite \
  "SELECT new_state, COUNT(*) FROM behavior_events GROUP BY new_state ORDER BY COUNT(*) DESC;"
```

---

## Engineering notes

A few things worth calling out that weren't just "run the tutorial":

- **The camera's RTSP limitation was discovered mid-project**, after purchase, when the deployed model turned out to be the non-Pro base E1 rather than a variant that actually supports streaming. Rather than treating this as a blocker, the pipeline was restructured around `cv2.VideoCapture()`'s file-vs-stream API equivalence, so the core logic needed zero changes — only the ingestion method did.
- **Zone coordinates were discovered, not measured** — clustering the trained model's own repeated detections across hundreds of frames turned out to be more reliable and far less tedious than manually reading pixel coordinates off screenshots.
- **Upload size was a real bottleneck**, not just a training one: full 4MP training images produced a 1.4GB dataset zip that stalled on home upload bandwidth. Since YOLO resizes every image to 640px for training regardless of source resolution, and label coordinates are stored normalized (0-1), downsizing images before upload cut the dataset to ~150MB with zero cost to label validity or training quality.
