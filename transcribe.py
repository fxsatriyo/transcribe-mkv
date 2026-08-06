#!/usr/bin/env python3
"""
Meeting Transcription Script
Transcribes MKV/MP4 video and MP3 audio files to text using OpenAI Whisper.

Usage:
    # Transcribe all supported files in a folder:
    python transcribe_meetings.py /path/to/meetings/

    # Transcribe a single file:
    python transcribe_meetings.py /path/to/meeting.mkv
    python transcribe_meetings.py /path/to/meeting.mp3

    # Specify output folder:
    python transcribe_meetings.py /path/to/meetings/ --output /path/to/transcripts/

    # Use a larger (more accurate) model:
    python transcribe_meetings.py /path/to/meetings/ --model medium

    # Use the turbo model (large-v3-turbo: near-large accuracy, much faster):
    python transcribe_meetings.py /path/to/meetings/ --model turbo

    # Include timestamps (one per segment, e.g. every ~5-10 seconds):
    python transcribe_meetings.py /path/to/meetings/ --timestamps

Requirements:
    pip install openai-whisper
    ffmpeg must be installed (https://ffmpeg.org)
"""

import argparse
import os
import sys
import subprocess
import tempfile
from pathlib import Path


def install_whisper():
    """Install openai-whisper if not present."""
    print("Installing openai-whisper (first-time setup)...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openai-whisper", "--break-system-packages", "-q"])
    print("Done.\n")


def format_timestamp(seconds: float) -> str:
    """Convert seconds to [HH:MM:SS] or [MM:SS] format."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"[{h:02d}:{m:02d}:{s:02d}]"
    return f"[{m:02d}:{s:02d}]"


def build_transcript(result: dict, timestamps: bool) -> str:
    """Format Whisper result into a transcript string."""
    if not timestamps:
        return result["text"].strip()

    lines = []
    for segment in result.get("segments", []):
        ts = format_timestamp(segment["start"])
        text = segment["text"].strip()
        lines.append(f"{ts} {text}")
    return "\n".join(lines)


def transcribe_file(media_path: Path, output_dir: Path, model, timestamps: bool = False):
    """Extract audio from a video or audio file and transcribe it."""
    output_path = output_dir / (media_path.stem + ".txt")

    if output_path.exists():
        print(f"  [skip] Transcript already exists: {output_path.name}")
        return output_path

    print(f"  Extracting audio from {media_path.name}...")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_audio = tmp.name

    try:
        # Extract audio with ffmpeg
        ffmpeg_result = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(media_path),
                "-vn",                  # no video
                "-acodec", "pcm_s16le", # WAV format Whisper prefers
                "-ar", "16000",         # 16kHz sample rate
                "-ac", "1",             # mono
                tmp_audio,
            ],
            capture_output=True,
            text=True,
        )
        if ffmpeg_result.returncode != 0:
            print(f"  [error] ffmpeg failed: {ffmpeg_result.stderr[-300:]}")
            return None

        print(f"  Transcribing (this may take a while for long recordings)...")
        result = model.transcribe(tmp_audio, verbose=False)
        text = build_transcript(result, timestamps)

        # Write transcript
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        duration = result.get("duration", 0)
        mins = int(duration // 60)
        secs = int(duration % 60)
        print(f"  [done] {output_path.name}  ({mins}m {secs}s of audio, {len(text):,} chars)")
        return output_path

    finally:
        if os.path.exists(tmp_audio):
            os.unlink(tmp_audio)


def main():
    parser = argparse.ArgumentParser(description="Transcribe MKV/MP4/MP3 meeting recordings to text files.")
    parser.add_argument("input", help="Path to an MKV/MP4/MP3 file or a folder containing them")
    parser.add_argument("--output", "-o", help="Output folder for transcripts (default: same as input)")
    parser.add_argument(
        "--model", "-m",
        default="base",
        choices=["tiny", "base", "small", "medium", "large", "turbo"],
        help=(
            "Whisper model. Larger = more accurate but slower. "
            "'turbo' is large-v3-turbo: close to large accuracy at a fraction of the time "
            "(requires openai-whisper 20240930 or newer). (default: base)"
        ),
    )
    parser.add_argument(
        "--timestamps", "-t",
        action="store_true",
        help="Prefix each segment with a timestamp like [MM:SS] or [HH:MM:SS]",
    )
    args = parser.parse_args()

    # Install whisper if needed
    try:
        import whisper
    except ImportError:
        install_whisper()
        import whisper

    input_path = Path(args.input)

    # Collect files to process
    media_exts = {".mkv", ".mp4", ".mp3"}
    if input_path.is_file():
        if input_path.suffix.lower() not in media_exts:
            print(f"Error: {input_path} is not a supported media file (.mkv, .mp4, .mp3).")
            sys.exit(1)
        files = [input_path]
        default_output = input_path.parent
    elif input_path.is_dir():
        files = sorted(
            f for f in input_path.iterdir()
            if f.is_file() and f.suffix.lower() in media_exts
        )
        default_output = input_path
        if not files:
            print(f"No media files (.mkv, .mp4, .mp3) found in: {input_path}")
            sys.exit(1)
    else:
        print(f"Error: {input_path} does not exist.")
        sys.exit(1)

    output_dir = Path(args.output) if args.output else default_output / "transcripts"

    print(f"Found {len(files)} media file(s)")
    print(f"Model: {args.model}  |  Timestamps: {'yes' if args.timestamps else 'no'}  |  Output folder: {output_dir}\n")

    # Load model once for all files
    print(f"Loading Whisper '{args.model}' model (downloads on first use)...")
    if args.model not in whisper.available_models():
        print(
            f"Error: this installation of openai-whisper does not know the '{args.model}' model.\n"
            f"       Available models: {', '.join(whisper.available_models())}\n"
            f"       Upgrade with: pip install -U openai-whisper"
        )
        sys.exit(1)
    model = whisper.load_model(args.model)
    print("Model ready.\n")

    succeeded, failed = [], []
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}")
        result = transcribe_file(f, output_dir, model, timestamps=args.timestamps)
        (succeeded if result else failed).append(f.name)

    print(f"\n{'='*50}")
    print(f"Done. {len(succeeded)} succeeded, {len(failed)} failed.")
    if failed:
        print("Failed files:", ", ".join(failed))
    if succeeded:
        print(f"Transcripts saved to: {output_dir}")


if __name__ == "__main__":
    main()