"""
build_release.py
────────────────
Package the annotated clips into a folder ready to upload as a dataset.

  release/egocentric-homes/
    README.md                     dataset card (numbers computed from the files)
    videos/<clip>.mp4             1080p H.264 with audio
    videos/metadata.csv           one row per clip (drives the dataset viewer)
    annotations/<clip>.json       per-frame hands, arms, masks, depth, quality
    masks/<clip>.tar              SAM 2.1 masks, PNG, original resolution
    depth/<clip>.tar              metric depth, 16-bit PNG in mm, 768x432
    retargeting/<clip>_<hand>.npz robot end-effector trajectory per hand

Resumable: a clip's outputs are skipped when they already exist.

Usage:
  python pipeline/build_release.py
  python pipeline/build_release.py --only WashingCup --out release/test
"""

import argparse
import csv
import io
import json
import shutil
import subprocess
import tarfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

PROC = Path("assets/processed")
DEPTH_SIZE = (768, 432)

# source clip name -> (release id, activity)
CLIPS = {
    "ChoppingOnion": ("chopping_onion", "Chopping an onion"),
    "Cutting Banana": ("cutting_banana", "Cutting a banana"),
    "FoldingPant": ("folding_pants", "Folding pants"),
    "FoldingSocks": ("folding_socks", "Folding socks"),
    "FoldingTshirt": ("folding_tshirt", "Folding a T-shirt"),
    "Making tea": ("making_tea", "Making tea"),
    "Throwing trash": ("throwing_trash", "Throwing away trash"),
    "WashibgClothsinWasher": ("loading_washing_machine", "Loading the washing machine"),
    "WashingCup": ("washing_cup", "Washing a cup"),
    "aranging shoes": ("arranging_shoes", "Arranging shoes on a rack"),
    "broming": ("sweeping", "Sweeping the floor"),
    "grab coffee from cuboard": ("coffee_from_cupboard", "Getting coffee from a cupboard"),
    "milk from fridge": ("milk_from_fridge", "Taking milk out of the fridge"),
    "milk in fridge": ("milk_into_fridge", "Putting milk into the fridge"),
    "moping": ("mopping", "Mopping the floor"),
    "organise cloths": ("organising_clothes", "Organising clothes"),
    "pour water": ("pouring_water", "Pouring water"),
    "trash": ("taking_out_trash", "Taking out the trash"),
    "washing a wisk": ("washing_whisk", "Washing a whisk"),
}


def find_video(name):
    for d in ("assets/videos", "DataVedios"):
        p = Path(d) / f"{name}.mp4"
        if p.exists():
            return p
    raise FileNotFoundError(name)


def encode_video(src, dst):
    if dst.exists():
        return
    tmp = dst.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                    "-vf", "scale=-2:1080", "-c:v", "libx264", "-crf", "23",
                    "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart", str(tmp)], check=True)
    tmp.rename(dst)


def _small_depth(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    small = cv2.resize(img, DEPTH_SIZE, interpolation=cv2.INTER_AREA)
    return path.name, cv2.imencode(".png", small)[1].tobytes()


def pack_depth(src_dir, dst, pool):
    if dst.exists():
        return
    files = sorted(src_dir.glob("frame_*.png"))
    tmp = dst.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as tar:
        for name, data in pool.imap(_small_depth, files, chunksize=16):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    tmp.rename(dst)


def pack_masks(src_dir, dst):
    if dst.exists():
        return
    tmp = dst.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as tar:
        for f in sorted(src_dir.glob("*.png")):
            tar.add(f, arcname=f.name)
    tmp.rename(dst)


def write_annotation(name, clip_id, activity, dst):
    """Rewrite the pipeline's JSON for release. Returns the clip's counts."""
    d = json.loads((PROC / "annotations" / f"{name}_full.json").read_text())
    w, h = (int(v) for v in d["resolution"].split("x"))
    counts = {"frames": len(d["frames"]), "frames_with_hands": 0, "hand_instances": 0,
              "keypoints": 0, "masks": 0, "depth_maps": 0}
    for fr in d["frames"]:
        fr.pop("narration_id", None)
        wrists = (fr.get("hands") or {}).get("wrists") or []
        counts["frames_with_hands"] += bool(wrists)
        counts["hand_instances"] += len(wrists)
        counts["keypoints"] += sum(len(x["keypoints"]) for x in wrists)
        seg = fr.get("segmentation") or {}
        for m in seg.get("masks") or []:
            if m.get("found") and m.get("mask_path"):
                counts["masks"] += 1
                m["mask_path"] = Path(m["mask_path"]).name      # inside masks/<clip>.tar
            else:
                m["mask_path"] = None
        if fr.get("depth"):
            counts["depth_maps"] += 1
            fr["depth"]["depth_path"] = Path(fr["depth"]["depth_path"]).name
            fr["depth"]["released_size"] = list(DEPTH_SIZE)
    qc = d.get("quality_control") or {}
    out = {
        "clip_id": clip_id, "activity": activity,
        "duration_sec": d["duration_sec"], "total_frames": d["total_frames"], "fps": d["fps"],
        "annotation_resolution": [w, h],
        "note": "Pixel coordinates (px, py) and masks are in annotation_resolution. "
                "Normalised x, y are resolution-independent. The released video is 1080p.",
        "quality_control": {"score": qc.get("score"), "issues": qc.get("issues", [])},
        "hand_detection_rate": d.get("hand_detection_rate"),
        "frames": d["frames"],
    }
    dst.write_text(json.dumps(out, separators=(",", ":")))
    counts.update(duration_sec=d["duration_sec"], fps=round(d["fps"], 3),
                  hand_detection_rate=d.get("hand_detection_rate"),
                  quality_score=qc.get("score"))
    return counts


CARD = """---
license: cc-by-nc-4.0
pretty_name: Egocentric Homes
task_categories:
- robotics
- keypoint-detection
- image-segmentation
- depth-estimation
tags:
- egocentric
- manipulation
- household
- hand-pose
- retargeting
size_categories:
- 10K<n<100K
---

# Egocentric Homes

First-person video of everyday household tasks, annotated frame by frame for
robot learning: hand keypoints, arm joints, hand and object masks, metric
depth, and the hand motion retargeted to a robot end-effector trajectory.

- **Project page:** https://aneessaheba.github.io/Egocentric_Homes/
- **Pipeline code (MIT):** https://github.com/aneessaheba/Egocentric_Homes

## At a glance

| | |
|---|---|
| Clips | {clips} |
| Activities | {activities} |
| Duration | {minutes:.1f} minutes |
| Frames | {frames:,} |
| Hand keypoints | {keypoints:,} |
| Segmentation masks | {masks:,} |
| Depth maps | {depth_maps:,} |
| Retargeted hand tracks | {tracks} |

All annotations are produced automatically by the pipeline. They have not
been corrected by hand and there is no manual ground truth.

## Layout

```
videos/<clip>.mp4              1080p H.264 with audio
videos/metadata.csv            one row per clip
annotations/<clip>.json        per-frame annotations
masks/<clip>.tar               PNG masks, original 4K resolution
depth/<clip>.tar               16-bit PNG, millimetres, {dw}x{dh}
retargeting/<clip>_<hand>.npz  robot end-effector trajectory
```

## Annotation layers

| Layer | Model | Stored as |
|---|---|---|
| Hand pose | MediaPipe Hands | 21 keypoints per hand, pixel and normalised |
| Arm pose | MediaPipe Pose | wrist and elbow pixels |
| Masks | SAM 2.1 (Hiera Tiny), prompted by the hand box | one PNG per hand and per held object |
| Depth | Depth Anything V2 Metric Indoor (Small) | 16-bit PNG, value / 1000 = metres |
| Quality | blur, exposure and stability checks | score and issues per clip |
| Retargeting | palm depth unprojection, smoothing, workspace fit | `ee_pos`, `gripper`, `valid` per frame |

Each frame in `annotations/<clip>.json`:

```json
{{"frame_id": 1200, "timestamp_sec": 40.04,
 "hands": {{"hands_found": 2, "wrists": [{{"label": "left", "confidence": 0.54,
            "px": 1598, "py": 1390, "keypoints": {{"WRIST": {{"px": 1598, "py": 1390,
            "x": 0.416, "y": 0.644, "z": 0.0}}, "...": "21 keypoints"}}}}]}},
 "arm": {{"left_wrist": {{"px": 1633, "py": 1359}}, "left_elbow": null}},
 "segmentation": {{"masks": [{{"category": "hand", "label": "left", "found": true,
                  "mask_path": "frame_001200_hand_left.png"}}]}},
 "depth": {{"depth_path": "frame_001200.png", "depth_unit": "mm", "depth_scale": 1000}}}}
```

Pixel coordinates and masks are in the original 3840x2160 frame; the
normalised `x`, `y` values are resolution-independent.

## Retargeted trajectories

`retargeting/<clip>_<hand>.npz` holds, per video frame: `ee_pos` (metres, in
a Franka Panda base frame), `gripper` (0 closed to 1 open, from the
thumb-index distance), `valid` (hand and depth both present), `t` and `fps`.
Positions are rescaled to fit the robot's workspace, so they keep the shape
and timing of the motion but not its true size. Wrist orientation is not
retargeted. The camera is treated as static.

## Clips

| Clip | Activity | Seconds | Frames | Hand detection |
|---|---|---|---|---|
{rows}

## Known limitations

- One recording setup and a small number of homes; not a diverse sample.
- Monocular depth has no reliable absolute scale.
- No camera pose, so head motion is mixed into the hand motion.
- Annotations are automatic and unverified.
- Narration transcripts are not included in this version.

## Licence

Data: CC BY-NC 4.0. Code: MIT. The annotations were produced with
third-party models that carry their own licences.

## Citation

```bibtex
@misc{{egocentrichomes2026,
  title  = {{Egocentric Homes: Annotated First-Person Household Video for Robot Learning}},
  author = {{{author}}},
  year   = {{2026}},
  url    = {{https://aneessaheba.github.io/Egocentric_Homes/}}
}}
```
"""


def main(args):
    out = Path(args.out)
    for sub in ("videos", "annotations", "masks", "depth", "retargeting"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows, tracks = [], 0
    with Pool(args.workers) as pool:
        for name, (cid, activity) in CLIPS.items():
            if args.only and name not in args.only:
                continue
            if not (PROC / "annotations" / f"{name}_full.json").exists():
                print(f"{name}: no annotation yet, skipped")
                continue
            print(f"{name} -> {cid}", flush=True)
            encode_video(find_video(name), out / "videos" / f"{cid}.mp4")
            counts = write_annotation(name, cid, activity, out / "annotations" / f"{cid}.json")
            pack_masks(PROC / "masks" / name, out / "masks" / f"{cid}.tar")
            pack_depth(PROC / "depth" / name, out / "depth" / f"{cid}.tar", pool)
            hands = []
            for hand in ("left", "right"):
                src = PROC / "sim" / f"{name}_{hand}_traj.npz"
                if src.exists():
                    shutil.copy(src, out / "retargeting" / f"{cid}_{hand}.npz")
                    hands.append(hand)
            tracks += len(hands)
            rows.append({"file_name": f"{cid}.mp4", "clip_id": cid, "activity": activity,
                         **counts, "retargeted_hands": " ".join(hands)})

    with open(out / "videos" / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total = lambda k: int(sum(r[k] for r in rows))
    table = "\n".join(
        f"| `{r['clip_id']}` | {r['activity']} | {r['duration_sec']:.0f} | {r['frames']:,} | "
        f"{100 * (r['hand_detection_rate'] or 0):.0f}% |" for r in rows)
    card = CARD.format(clips=len(rows), activities=len({r["activity"] for r in rows}),
                       minutes=sum(r["duration_sec"] for r in rows) / 60, frames=total("frames"),
                       keypoints=total("keypoints"), masks=total("masks"),
                       depth_maps=total("depth_maps"), tracks=tracks,
                       dw=DEPTH_SIZE[0], dh=DEPTH_SIZE[1], rows=table, author=args.author)
    (out / "README.md").write_text(card)
    summary = {k: total(k) for k in ("frames", "frames_with_hands", "hand_instances",
                                     "keypoints", "masks", "depth_maps")}
    summary.update(clips=len(rows), retargeted_tracks=tracks)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="release/egocentric-homes")
    ap.add_argument("--only", nargs="*", help="Source clip names to include")
    ap.add_argument("--author", default="Guddi, Anees Saheba")
    ap.add_argument("--workers", type=int, default=4)
    main(ap.parse_args())
