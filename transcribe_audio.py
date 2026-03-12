#!/usr/bin/env python3
"""
Audio and Video Transcription Script
Uses OpenAI Whisper API endpoint to transcribe audio and video files.
"""

import os
import sys
import argparse
import requests
from pathlib import Path
from typing import Optional, List


class TranscriptionClient:
    """Client for transcribing audio/video files using OpenAI Whisper API."""
    
    def __init__(self, api_url: str = "http://192.168.0.11:8080/v1", 
                 model: str = "whisper-small",
                 api_key: Optional[str] = None):
        """
        Initialize the transcription client.
        
        Args:
            api_url: Base URL for the OpenAI endpoint
            model: Model name (default: whisper-small)
            api_key: Optional API key for authentication
        """
        self.api_url = api_url.rstrip('/')
        self.model = model
        self.api_key = api_key
        self.endpoint = f"{self.api_url}/audio/transcriptions"
    
    def transcribe(self, file_path: str, 
                   language: Optional[str] = None,
                   temperature: float = 0.0,
                   response_format: str = "json",
                   timestamp: Optional[str] = None) -> dict:
        """
        Transcribe an audio or video file.
        
        Args:
            file_path: Path to the audio/video file
            language: Language code (e.g., 'en', 'es', 'fr') - optional
            temperature: Sampling temperature (0.0 = deterministic)
            response_format: Response format ('json', 'verbose_json', 'text', 'srt', 'vtt')
            timestamp: Timestamp granularity ('none', 'char', 'segment')
            
        Returns:
            Transcription result as a dictionary
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not self._is_supported_audio_file(file_path):
            raise ValueError(f"Unsupported audio file type: {file_path.suffix}")
        
        files = {
            'file': open(file_path, 'rb')
        }
        
        data = {
            'model': self.model,
            'temperature': temperature
        }
        
        if language:
            data['language'] = language
        
        if response_format:
            data['response_format'] = response_format
        
        if timestamp:
            data['timestamp'] = timestamp
        
        headers = {}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        
        try:
            response = requests.post(
                self.endpoint,
                files=files,
                data=data,
                headers=headers
            )
            response.raise_for_status()
            
            if response_format == 'json':
                return response.json()
            elif response_format == 'text':
                return {'text': response.text}
            else:
                return response.json()
                
        finally:
            files['file'].close()
    
    def _is_supported_audio_file(self, file_path: Path) -> bool:
        """Check if the file is a supported audio format."""
        supported_extensions = {
            '.mp3', '.wav', '.mp4', '.mpeg', '.mpga', '.m4a',
            '.ogg', '.webm', '.flac', '.aac', '.wma', '.mov', '.3gp'
        }
        return file_path.suffix.lower() in supported_extensions
    
    def transcribe_batch(self, file_paths: List[str], **kwargs) -> dict:
        """
        Transcribe multiple files.
        
        Args:
            file_paths: List of file paths to transcribe
            **kwargs: Additional arguments passed to transcribe()
            
        Returns:
            Dictionary with results for each file
        """
        results = {}
        for file_path in file_paths:
            try:
                results[file_path] = self.transcribe(file_path, **kwargs)
            except Exception as e:
                results[file_path] = {'error': str(e)}
        return results


def extract_audio_from_video(video_path: str, output_path: Optional[str] = None) -> str:
    """
    Extract audio from a video file using ffmpeg.
    
    Args:
        video_path: Path to the video file
        output_path: Output path for the audio file (optional)
        
    Returns:
        Path to the extracted audio file
    """
    import subprocess
    
    video_path = Path(video_path)
    
    if output_path is None:
        output_path = video_path.with_suffix('.mp3')
    else:
        output_path = Path(output_path)
    
    # Check if ffmpeg is available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise RuntimeError("ffmpeg is not installed or not in PATH. Install it to convert video files.")
    
    cmd = [
        'ffmpeg',
        '-i', str(video_path),
        '-vn',  # No video
        '-acodec', 'libmp3lame',  # MP3 audio codec
        '-q:a', '2',  # High quality
        '-y',  # Overwrite output file if exists
        str(output_path)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")
    
    return str(output_path)


def print_transcription(result: dict, include_timestamps: bool = False):
    """Print transcription result in a readable format."""
    if 'error' in result:
        print(f"Error: {result['error']}")
        return
    
    if 'text' in result:
        print(result['text'])
        return
    
    # Verbose JSON format
    if 'text' in result:
        print(f"Text: {result['text']}")
    
    if 'language' in result:
        print(f"Language: {result['language']}")
    
    if 'duration' in result:
        print(f"Duration: {result['duration']} seconds")
    
    if 'segments' in result and include_timestamps:
        print("\nSegments:")
        for i, segment in enumerate(result['segments'], 1):
            start = segment.get('start', 0)
            end = segment.get('end', 0)
            text = segment.get('text', '')
            print(f"  [{start:.1f}s - {end:.1f}s] {text}")


def main():
    parser = argparse.ArgumentParser(
        description='Transcribe audio and video files using OpenAI Whisper API',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Transcribe a single audio file
  python transcribe_audio.py input.mp3
  
  # Transcribe with a specific language
  python transcribe_audio.py input.wav --language en
  
  # Transcribe a video file (extracts audio automatically)
  python transcribe_audio.py video.mp4
  
  # Get transcription with timestamps
  python transcribe_audio.py input.mp3 --timestamps
  
  # Save transcription to file
  python transcribe_audio.py input.mp3 --output result.txt
  
  # Transcribe multiple files
  python transcribe_audio.py file1.mp3 file2.wav file3.mp4
        """
    )
    
    parser.add_argument('files', nargs='+', help='Audio or video file(s) to transcribe')
    parser.add_argument('--url', '-u', default='http://192.168.0.11:8080/v1',
                        help='OpenAI API endpoint URL (default: http://192.168.0.11:8080/v1)')
    parser.add_argument('--model', '-m', default='whisper-small',
                        help='Model name (default: whisper-small)')
    parser.add_argument('--language', '-l', default=None,
                        help='Language code (e.g., en, es, fr). Auto-detect if not specified.')
    parser.add_argument('--temperature', '-t', type=float, default=0.0,
                        help='Sampling temperature (default: 0.0)')
    parser.add_argument('--format', '-f', choices=['json', 'text', 'srt', 'vtt'],
                        default='json', help='Output format (default: json)')
    parser.add_argument('--timestamps', action='store_true',
                        help='Include timestamps in output')
    parser.add_argument('--output', '-o', default=None,
                        help='Output file path (default: print to stdout)')
    parser.add_argument('--api-key', '-k', default=None,
                        help='API key for authentication (optional)')
    
    args = parser.parse_args()
    
    # Create client
    client = TranscriptionClient(
        api_url=args.url,
        model=args.model,
        api_key=args.api_key
    )
    
    # Process each file
    results = {}
    for file_path in args.files:
        file_path = Path(file_path)
        
        # Handle video files
        if file_path.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.3gp'}:
            print(f"Processing video file: {file_path}")
            try:
                audio_path = extract_audio_from_video(str(file_path))
                print(f"Extracted audio: {audio_path}")
                result = client.transcribe(
                    audio_path,
                    response_format=args.format,
                    language=args.language,
                    temperature=args.temperature
                )
                results[str(file_path)] = result
                # Clean up extracted audio
                if os.path.exists(audio_path) and audio_path != str(file_path):
                    os.remove(audio_path)
            except Exception as e:
                results[str(file_path)] = {'error': str(e)}
                print(f"Error processing {file_path}: {e}")
        else:
            # Handle audio files
            print(f"Processing audio file: {file_path}")
            try:
                result = client.transcribe(
                    file_path,
                    response_format=args.format,
                    language=args.language,
                    temperature=args.temperature
                )
                results[str(file_path)] = result
            except Exception as e:
                results[str(file_path)] = {'error': str(e)}
                print(f"Error processing {file_path}: {e}")
    
    # Print results
    output_text = []
    for file_path, result in results.items():
        output_text.append(f"\n{'='*60}")
        output_text.append(f"File: {file_path}")
        output_text.append(f"{'='*60}")
        print_transcription(result, include_timestamps=args.timestamps)
    
    # Save to file if specified
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write('\n'.join(output_text))
        print(f"\nTranscription saved to: {args.output}")
    else:
        print('\n'.join(output_text))


if __name__ == '__main__':
    main()
