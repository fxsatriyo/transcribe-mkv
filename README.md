# transcribe

Transcribe MKV/MP4 video and MP3 audio meeting recordings to text using [OpenAI Whisper](https://github.com/openai/whisper).

The script extracts audio from each recording with `ffmpeg`, runs it through Whisper, and writes a `.txt` transcript next to the input (or to a folder you choose). It works on a single file or a whole folder of recordings, and skips any file that already has a transcript.

## Requirements

- **Python 3.7+**
- **ffmpeg** — must be on your `PATH` ([download](https://ffmpeg.org))
- **openai-whisper** — installed automatically on first run if missing, or manually:

  ```bash
  pip install openai-whisper
  ```

## Usage

```bash
# Transcribe all MKV/MP4/MP3 files in a folder
python transcribe.py /path/to/meetings/

# Transcribe a single file (.mkv, .mp4 or .mp3)
python transcribe.py /path/to/meeting.mp4
python transcribe.py /path/to/meeting.mp3

# Choose an output folder for transcripts
python transcribe.py /path/to/meetings/ --output /path/to/transcripts/

# Use a larger, more accurate model
python transcribe.py /path/to/meetings/ --model medium

# Use the turbo model (large-v3-turbo) — near-large accuracy, much faster
python transcribe.py /path/to/meetings/ --model turbo

# Prefix each segment with a timestamp ([MM:SS] or [HH:MM:SS])
python transcribe.py /path/to/meetings/ --timestamps
```

## Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `input` | — | required | Path to an MKV/MP4/MP3 file or a folder of such files |
| `--output` | `-o` | `<input>/transcripts` | Output folder for transcript files |
| `--model` | `-m` | `base` | Whisper model: `tiny`, `base`, `small`, `medium`, `large`, `turbo`. Larger = more accurate but slower |
| `--timestamps` | `-t` | off | Prefix each segment with a timestamp |

## How it works

1. Collects `.mkv`, `.mp4` and `.mp3` files from the input path (single file or folder).
2. Loads the chosen Whisper model once (downloaded on first use).
3. For each file:
   - Extracts/converts to mono 16 kHz WAV audio via `ffmpeg`.
   - Transcribes the audio with Whisper.
   - Writes a `.txt` file named after the input file.
   - Skips the file if its transcript already exists.
4. Prints a summary of succeeded and failed files.

## Output

Transcripts are written as UTF-8 `.txt` files. By default they go to a `transcripts/` folder beside the input. With `--timestamps`, each line looks like:

```
[00:05] Welcome everyone, let's get started.
[00:12] First item on the agenda...
```

## Notes

- The first run for a given model downloads the model weights; later runs reuse the cache.
- Larger models need more memory and time. A GPU speeds transcription up considerably but is not required.
- `turbo` is an alias for `large-v3-turbo`, a pruned/distilled version of `large-v3`. It needs roughly the same VRAM as `medium` (~6 GB) while being close to `large` in quality and several times faster. It is transcription-only — it is not trained for translation to English.
- `turbo` requires **openai-whisper 20240930 or newer**. If your installed version is older, the script lists the models it does know and tells you to run `pip install -U openai-whisper`.
