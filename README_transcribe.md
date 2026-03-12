# Audio/Video Transcription Script

A Python script to transcribe audio and video files using the OpenAI Whisper API endpoint.

## Requirements

- Python 3.7+
- `requests` library
- `ffmpeg` (for video file support)

Install Python dependencies:
```bash
pip install -r requirements.txt
```

Install ffmpeg (Ubuntu/Debian):
```bash
sudo apt-get install ffmpeg
```

## Usage

### Full-Featured Script (`transcribe_audio.py`)

```bash
# Transcribe a single audio file
python transcribe_audio.py input.mp3

# Transcribe with specific language
python transcribe_audio.py input.wav --language en

# Transcribe a video file (extracts audio automatically)
python transcribe_audio.py video.mp4

# Get transcription with timestamps
python transcribe_audio.py input.mp3 --timestamps

# Save transcription to file
python transcribe_audio.py input.mp3 --output result.txt

# Transcribe multiple files
python transcribe_audio.py file1.mp3 file2.wav file3.mp4

# Use custom endpoint
python transcribe_audio.py input.mp3 --url http://custom-endpoint/v1
```

### Simple Script (`transcribe_simple.py`)

```bash
# Quick transcription
python transcribe_simple.py input.mp3

# With language
python transcribe_simple.py input.wav --language es

# With custom model
python transcribe_simple.py input.mp3 --model whisper-medium
```

## Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--url, -u` | OpenAI API endpoint URL | `http://192.168.0.11:8080/v1` |
| `--model, -m` | Model name | `whisper-small` |
| `--language, -l` | Language code (e.g., en, es, fr) | Auto-detect |
| `--temperature, -t` | Sampling temperature | `0.0` |
| `--format, -f` | Output format (json, text, srt, vtt) | `json` |
| `--timestamps` | Include timestamps in output | `False` |
| `--output, -o` | Output file path | Print to stdout |
| `--api-key, -k` | API key for authentication | None |

## Supported File Formats

**Audio:** mp3, wav, mp4, mpeg, mpga, m4a, ogg, webm, flac, aac, wma

**Video:** mp4, mov, avi, mkv, webm (audio extracted automatically)

## Example Output

```
============================================================
File: input.mp3
============================================================
Text: Hello, this is a test transcription. The audio quality is good.

Language: en
Duration: 12.5 seconds

Segments:
  [0.0s - 3.2s] Hello, this is a test transcription.
  [3.2s - 12.5s] The audio quality is good.
```

## Programmatic Usage

```python
from transcribe_audio import TranscriptionClient

# Create client
client = TranscriptionClient(
    api_url="http://192.168.0.11:8080/v1",
    model="whisper-small"
)

# Transcribe a file
result = client.transcribe("input.mp3", language="en")
print(result['text'])

# Transcribe with timestamps
result = client.transcribe("input.mp3", response_format="verbose_json")
for segment in result['segments']:
    print(f"[{segment['start']:.1f}s] {segment['text']}")

# Batch transcribe
results = client.transcribe_batch(["file1.mp3", "file2.wav"])
```

## Notes

- The script automatically extracts audio from video files using ffmpeg
- Temperature of 0.0 is used by default for deterministic results
- Language auto-detection is enabled when not specified
- For best results, ensure audio files are clear and not too noisy
