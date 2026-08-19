# `pipeline.quality_gate`

Source: [`pipeline/quality_gate.py`](../../pipeline/quality_gate.py)

quality_gate.py
────────────────
QC gate that quarantines low-quality clips instead of silently letting them
into the dataset.

Runs quality_check.py's scoring on a video, and if score < REJECT_THRESHOLD,
moves the real .mp4 out of assets/videos/ into assets/videos/rejected/ —
nothing is ever deleted — with a copy of its quality report saved alongside
so the reason for rejection travels with the clip. The original report also
stays in assets/processed/quality/ as the full historical record of every
clip ever scored. Clips that pass the gate are left exactly where they are.

Once a clip is in assets/videos/rejected/, it's no longer picked up by the
rest of the pipeline — every other module's directory listing of
assets/videos/ is non-recursive, so the rejected/ subfolder is naturally
skipped without needing an explicit exclude list.

Usage:
  Single video : python pipeline/quality_gate.py assets/videos/WashingCup.mp4
  All videos   : python pipeline/quality_gate.py assets/videos/
  Dry run      : python pipeline/quality_gate.py assets/videos/ --dry-run

## `gate_video(video_path: Path, dry_run: bool=False) -> dict`

Score one video; move it to rejected/ if below threshold. Returns the quality report.

dry_run=True scores and prints the verdict but never moves any files.

## `print_summary(reports: list)`

_No docstring; see source for behaviour._
