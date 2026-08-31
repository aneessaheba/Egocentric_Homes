# `pipeline.transcribe`

Source: [`pipeline/transcribe.py`](../../pipeline/transcribe.py)

transcribe.py
─────────────
Extracts audio from a video, transcribes it with local OpenAI Whisper
(no internet / no API key required), burns subtitles into a new video,
and saves everything as .srt, .json, and a subtitled .mp4.

Outputs:
  assets/processed/narrations/[clip_name].srt
  assets/processed/narrations/[clip_name].json
  assets/processed/subtitled/[clip_name]_subtitled.mp4

Usage:
  python pipeline/transcribe.py assets/videos/WashingCup.mp4
  python pipeline/transcribe.py assets/videos/WashingCup.mp4 --language hi   # Hindi
  python pipeline/transcribe.py assets/videos/WashingCup.mp4 --language es   # Spanish

## `check_ffmpeg()`

Make sure ffmpeg is installed and reachable.
If not found, print installation instructions and exit.
