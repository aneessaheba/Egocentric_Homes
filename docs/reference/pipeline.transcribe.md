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

## `extract_audio(video_path: Path, audio_path: Path)`

Pull only the audio stream out of the video and save it as a WAV file.

Why WAV at 16 kHz mono?
  Whisper was trained on audio at 16 000 samples per second (16 kHz), mono.
  Giving it exactly that format gives the best transcription accuracy.

## `transcribe_audio(audio_path: Path, model, language: str='en') -> list`

Run Whisper on the WAV file and return a list of timed segments.

Each segment is a dict like:
  {"id": 1, "start": 0.0, "end": 2.3, "text": "I am picking up the cup"}

Whisper breaks the audio into sentence-like chunks automatically.
word_timestamps=True asks Whisper to also track timing at the word level,
which makes the segment boundaries more precise.

## `write_srt(segments: list, srt_path: Path)`

Write segments to a .srt (SubRip Text) subtitle file.

The SRT format looks like this:

    1
    00:00:00,000 --> 00:00:02,300
    I am picking up the cup

    2
    00:00:02,300 --> 00:00:05,100
    I am turning on the tap

The blank line between entries is required by the SRT standard.

## `parse_srt(srt_path: Path) -> list`

Parse a .srt file and return a list of subtitle dicts.
Each dict: {"start": float_seconds, "end": float_seconds, "text": str}

## `burn_subtitles(video_path: Path, srt_path: Path, output_path: Path)`

Burn subtitles into the video using OpenCV — no libass/ffmpeg filter needed.

Reads every frame, draws the active subtitle text in white with a black
outline at the bottom-center, then writes a new video with the same FPS.
Audio is re-muxed from the original with a second ffmpeg call.

## `write_json(clip_name: str, segments: list, total_duration: float, json_path: Path)`

Save the transcription as a structured JSON file.

Format:
{
  "clip_name": "WashingCup",
  "total_segments": 12,
  "total_duration_sec": 76.1,
  "narrations": [ {"id": 1, "start": 0.0, "end": 2.3, "text": "..."}, ... ]
}

## `process_video(video_path: str, language: str='en')`

Runs all transcription steps for one video file end-to-end.

language: ISO 639-1 code passed to Whisper (default "en").
          Use "hi" for Hindi, "es" for Spanish, etc.
          Pass None to let Whisper auto-detect.
