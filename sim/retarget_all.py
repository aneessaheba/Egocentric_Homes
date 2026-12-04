"""
retarget_all.py
───────────────
Retarget and replay every clip that has hand pose and depth, and summarise
tracking accuracy across clips.

For each clip the hand with more usable frames is retargeted (retarget.py)
and tracked by the simulated Panda (replay.py). Results go to
assets/processed/sim/retarget_summary.json.

Usage:
  python sim/retarget_all.py
  python sim/retarget_all.py --pitch 60
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as replay_mod      # noqa: E402
import retarget as retarget_mod  # noqa: E402

HAND_DIR = Path("assets/processed/hand_pose")
OUT = Path("assets/processed/sim/retarget_summary.json")


def ready_clips():
    for path in sorted(HAND_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        frames = data.get("frames") or []
        if frames and isinstance(frames[0].get("hands"), dict) and "depth" in frames[len(frames) // 2]:
            yield path.stem, data


def better_hand(data):
    counts = {"left": 0, "right": 0}
    for fr in data["frames"]:
        for h in fr["hands"]["wrists"]:
            counts[h["label"].lower()] = counts.get(h["label"].lower(), 0) + 1
    return max(counts, key=counts.get)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitch", type=float, default=60.0, help="Assumed downward camera pitch (deg)")
    args = ap.parse_args()

    rows = []
    for clip, data in ready_clips():
        hand = better_hand(data)
        try:
            retarget_mod.retarget(clip, hand, pitch_deg=args.pitch)
            rep = replay_mod.replay(clip, hand)
        except SystemExit as e:
            print(f"{clip}: skipped ({e})")
            continue
        err = rep["tracking_error_mm"]
        rows.append({"clip": clip, "hand": hand, "duration_s": rep["duration_s"],
                     "coverage_pct": rep["retarget"]["coverage_pct"],
                     "scale": rep["retarget"]["assumptions"]["scale"],
                     "mean_mm": err["mean"], "p95_mm": err["p95"], "max_mm": err["max"],
                     "within_10mm_pct": rep["within_10mm_pct"],
                     "at_joint_limit_pct": rep["at_joint_limit_pct"]})
        print(f"{clip:32s} {hand:5s} mean {err['mean']:6.2f} mm  p95 {err['p95']:6.2f} mm  "
              f"<10mm {rep['within_10mm_pct']:5.1f}%  coverage {rep['retarget']['coverage_pct']:5.1f}%")

    if rows:
        mean = np.array([r["mean_mm"] for r in rows])
        summary = {"clips": len(rows), "camera_pitch_deg": args.pitch,
                   "mean_error_mm": {"mean": round(float(mean.mean()), 2), "std": round(float(mean.std()), 2),
                                     "min": round(float(mean.min()), 2), "max": round(float(mean.max()), 2)},
                   "within_10mm_pct_mean": round(float(np.mean([r["within_10mm_pct"] for r in rows])), 1),
                   "total_duration_s": round(float(sum(r["duration_s"] for r in rows)), 1),
                   "per_clip": rows}
        OUT.write_text(json.dumps(summary, indent=2))
        print(f"\n{len(rows)} clips: mean tracking error {summary['mean_error_mm']['mean']} "
              f"± {summary['mean_error_mm']['std']} mm  ->  {OUT}")
