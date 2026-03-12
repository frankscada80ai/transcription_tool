#!/usr/bin/env python3
"""
Simple audio/video transcription using OpenAI Whisper API.
Quick one-liner usage for transcribing files.
"""

import os
import sys
import requests
from pathlib import Path


def transcribe_file(file_path: str, 
                    url: str = "http://192.168.0.11:8080/v1",
                    model: str = "whisper-small",
                    language: str = None) -> str:
    """
    Transcribe a single audio or video file.
    
    Args:
        file_path: Path to the audio/video file
        url: OpenAI API endpoint URL
        model: Model name
        language: Language code (optional)
        
    Returns:
        Transcription text
    """
    file_path = Path(file_path)
    
    # Extract audio from video if needed
    if file_path.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}:
        import subprocess
        audio_path = file_path.with_suffix('.mp3')
        subprocess.run([
            'ffmpeg', '-i', str(file_path), '-vn', '-acodec', 'libmp3lame', '-q:a', '2', '-y', str(audio_path)
        ], capture_output=True)
        file_path = audio_path
    
    # Prepare the request
    files = {'file': open(file_path, 'rb')}
    data = {'model': model, 'temperature': 0.0}
    if language:
        data['language'] = language
    
    # Make the request
    response = requests.post(f"{url.rstrip('/')}/audio/transcriptions", files=files, data=data)
    response.raise_for_status()
    
    # Clean up extracted audio
    if file_path.suffix == '.mp3' and file_path != Path(file_path).with_suffix('.mp3'):
        try:
            os.remove(file_path)
        except:
            pass
    
    return response.json().get('text', '')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python transcribe_simple.py <audio_file> [options]")
        print("Options:")
        print("  --language <code>  Set language (e.g., en, es, fr)")
        print("  --model <name>     Set model (default: whisper-small)")
        sys.exit(1)
    
    file_path = sys.argv[1]
    language = None
    model = "whisper-small"
    
    # Parse optional arguments
    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == '--language' and i + 1 < len(sys.argv):
            language = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == '--model' and i + 1 < len(sys.argv):
            model = sys.argv[i + 1]
            i += 2
        else:
            i += 1
    
    try:
        text = transcribe_file(file_path, model=model, language=language)
        print(text)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
