"""
annotate_batch.py
─────────────────
Run the annotation stages over many clips without the heavy side effects of
run_pipeline.py. Meant for annotating a whole collection on one machine.

Differences from run_pipeline.py:
  • No per-frame 4K preview PNGs (they cost about 9 MB per frame per stage).
  • Clips are scored but never moved to assets/videos/rejected/.
  • No transcription: only narrated clips should get a narration file.
  • Resumable per stage: a stage is skipped when its output already exists.
  • Shortest clips first, so results arrive early.

Outputs per clip are the same files run_pipeline.py writes:
  assets/processed/hand_pose/<clip>.json   (hand pose + segmentation + depth)
  assets/processed/arm_pose/<clip>.json
  assets/processed/masks/<clip>/, assets/processed/depth/<clip>/
  assets/processed/quality/<clip>_quality.json
  assets/processed/annotations/<clip>_full.json

Usage:
  python pipeline/annotate_batch.py                       # every clip in assets/videos
  python pipeline/annotate_batch.py --extra DataVedios    # also clips found only there
  python pipeline/annotate_batch.py --skip "Making tea"   # leave a clip out
"""

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))

HAND_DIR = Path("assets/processed/hand_pose")
ARM_DIR = Path("assets/processed/arm_pose")
DEPTH_DIR = Path("assets/processed/depth")
QUALITY_DIR = Path("assets/processed/quality")
ANN_DIR = Path("assets/processed/annotations")
BACKUP_DIR = Path("assets/processed/hand_pose_old_schema")
STATUS = Path("logs/annotate_batch_status.json")


def frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def load_hand_json(clip: str):
    path = HAND_DIR / f"{clip}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def hand_done(clip: str) -> bool:
    """True when the hand pose JSON exists in the current schema."""
    data = load_hand_json(clip)
    if not data or not data.get("frames"):
        return False
    hands = data["frames"][0].get("hands")
    return isinstance(hands, dict) and "wrists" in hands


def layer_done(clip: str, key: str) -> bool:
    data = load_hand_json(clip)
    if not data or not data.get("frames"):
        return False
    frames = data["frames"]
    return all(key in frames[i] for i in (0, len(frames) // 2, len(frames) - 1))


def run(clips, status):
    import arm_pose, depth, hand_pose, quality_check, run_pipeline, segmentation
    metadata = run_pipeline.load_clip_metadata()

    for index, video in enumerate(clips):
        clip = video.stem
        entry = status.setdefault(clip, {"video": str(video), "stages": {}})
        print(f"\n{'═' * 60}\n  [{index + 1}/{len(clips)}] {clip}\n{'═' * 60}", flush=True)

        old = HAND_DIR / f"{clip}.json"
        if old.exists() and not hand_done(clip):       # keep the older-format file
            BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(BACKUP_DIR / old.name))

        stages = [
            ("hand_pose", lambda: hand_done(clip),
             lambda: hand_pose.process_video(str(video), save_frames=False)),
            ("arm_pose", lambda: (ARM_DIR / f"{clip}.json").exists(),
             lambda: arm_pose.process_video(str(video), save_frames=False)),
            ("segmentation", lambda: layer_done(clip, "segmentation"),
             lambda: segmentation.process_video(str(video), save_frames=False)),
            ("depth", lambda: layer_done(clip, "depth"),
             lambda: depth.process_video(str(video))),
            ("quality", lambda: (QUALITY_DIR / f"{clip}_quality.json").exists(),
             lambda: quality_check.analyse_video(video)),
        ]
        for name, done, func in stages:
            if done():
                entry["stages"].setdefault(name, "already done")
                continue
            if name in ("segmentation", "depth") and not hand_done(clip):
                entry["stages"][name] = "skipped: no hand pose"
                continue
            t0 = time.time()
            try:
                func()
                entry["stages"][name] = f"ok in {time.time() - t0:.0f}s"
            except (Exception, SystemExit) as e:
                traceback.print_exc()
                entry["stages"][name] = f"FAILED: {e}"
            save_status(status)

        try:
            annotation = run_pipeline.build_annotation(video, index, metadata)
            if annotation is not None:
                ANN_DIR.mkdir(parents=True, exist_ok=True)
                (ANN_DIR / f"{clip}_full.json").write_text(json.dumps(annotation, indent=2))
                entry["stages"]["merge"] = "ok"
        except Exception as e:
            traceback.print_exc()
            entry["stages"]["merge"] = f"FAILED: {e}"
        entry["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_status(status)


def save_status(status):
    STATUS.parent.mkdir(exist_ok=True)
    STATUS.write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default="assets/videos")
    ap.add_argument("--extra", default=None, help="Second folder; only clips not in --videos are used")
    ap.add_argument("--skip", nargs="*", default=[], help="Clip names to leave out")
    ap.add_argument("--only", nargs="*", default=None, help="Process only these clip names")
    args = ap.parse_args()

    found = {p.stem: p for p in sorted(Path(args.videos).glob("*.mp4")) if "_subtitled" not in p.stem}
    if args.extra:
        for p in sorted(Path(args.extra).glob("*.mp4")):
            found.setdefault(p.stem, p)
    clips = [p for name, p in found.items()
             if name not in args.skip and (args.only is None or name in args.only)]
    clips.sort(key=frame_count)
    print(f"{len(clips)} clips, {sum(frame_count(c) for c in clips)} frames")
    for c in clips:
        print(f"  {frame_count(c):>6}  {c}")

    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    run(clips, status)
    print("\nBatch finished.")
