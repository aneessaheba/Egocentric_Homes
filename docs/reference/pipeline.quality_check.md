# `pipeline.quality_check`

Source: [`pipeline/quality_check.py`](../../pipeline/quality_check.py)

quality_check.py
────────────────
Video quality checker for egocentric household activity recordings.

Runs 5 checks per video (basic properties, hand detection, blur, brightness,
audio narration) and produces a scored quality report saved as JSON.

Usage:
  Single video : python pipeline/quality_check.py assets/videos/WashingCup.mp4
  All videos   : python pipeline/quality_check.py assets/videos/

## `ffprobe(video_path: Path) -> dict`

Run ffprobe on a video and return the parsed JSON output.

## `check_basic(video_path: Path) -> dict`

Return basic video properties using OpenCV and ffprobe.

## `check_hands(video_path: Path) -> dict`

Sample every 10th frame, detect hands, return detection statistics.

## `check_blur(video_path: Path) -> dict`

Sample every 10th frame, compute Laplacian variance (blur score).

## `check_brightness(video_path: Path) -> dict`

Sample every 10th frame, compute average pixel brightness.

## `check_narration(video_path: Path, has_audio: bool) -> dict`

If video has audio, extract it and run Whisper to detect narration.

## `compute_score(basic: dict, hands: dict, blur: dict, brightness: dict, narr: dict) -> tuple`

Compute a 0-100 quality score and return (score, list_of_issues).

## `verdict(score: int) -> str`

Return a verdict string based on the score.

## `print_report(video_path: Path, basic: dict, hands: dict, blur: dict, brightness: dict, narr: dict, score: int)`

Print a formatted quality report for one video to the terminal.

## `analyse_video(video_path: Path) -> dict`

Run all checks on one video and return the full result dict.

## `print_summary(reports: list)`

Print a summary table of all processed videos.
