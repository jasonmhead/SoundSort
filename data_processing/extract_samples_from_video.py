#!/usr/bin/env python3
"""
Extract sounds from video, split by silence, trim silence, and extract corresponding frames.

Output format:
- Audio: [start_time]-[end_time]_[random_id].wav
- Frame: [random_id].jpg (extracted at midpoint of time period)
"""

import subprocess
import re
import os
import sys
import argparse
import uuid
from pathlib import Path
from datetime import timedelta


def format_time(seconds):
    """Convert seconds to HH:MM:SS.mmm format."""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def parse_time(time_str):
    """Parse time string from ffmpeg output to seconds."""
    # Handle both HH:MM:SS.mmm and seconds format
    if ':' in time_str:
        parts = time_str.split(':')
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2])
        return hours * 3600 + minutes * 60 + seconds
    return float(time_str)


def detect_silences(video_path, silence_threshold=-50, min_silence_duration=0.5):
    """
    Detect silent portions in video using ffmpeg silencedetect filter.
    Returns list of (silence_start, silence_end) tuples.
    """
    cmd = [
        'ffmpeg',
        '-i', video_path,
        '-af', f'silencedetect=noise={silence_threshold}dB:d={min_silence_duration}',
        '-f', 'null',
        '-'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stderr
    
    # Parse silence detection output
    silence_starts = re.findall(r'silence_start: ([\d\.]+)', output)
    silence_ends = re.findall(r'silence_end: ([\d\.]+)', output)
    
    silences = []
    for start, end in zip(silence_starts, silence_ends):
        silences.append((float(start), float(end)))
    
    # Handle case where video ends during silence
    if len(silence_starts) > len(silence_ends):
        # Get video duration
        duration_cmd = [
            'ffprobe',
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ]
        duration_result = subprocess.run(duration_cmd, capture_output=True, text=True)
        video_duration = float(duration_result.stdout.strip())
        silences.append((float(silence_starts[-1]), video_duration))
    
    return silences


def get_sound_segments(video_path, silences):
    """
    Convert silence periods to sound segments (non-silent portions).
    Returns list of (start_time, end_time) tuples.
    """
    # Get video duration
    cmd = [
        'ffprobe',
        '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    duration = float(result.stdout.strip())
    
    if not silences:
        # No silences detected, entire video is one sound
        return [(0, duration)]
    
    segments = []
    current_pos = 0.0
    
    for silence_start, silence_end in silences:
        if silence_start > current_pos:
            # There's a sound segment before this silence
            segments.append((current_pos, silence_start))
        current_pos = silence_end
    
    # Check if there's a sound segment after the last silence
    if current_pos < duration:
        segments.append((current_pos, duration))
    
    return segments


def trim_silence_from_segment(input_audio, output_audio, silence_threshold=-50):
    """
    Trim silence from the beginning and end of an audio segment.
    """
    # First detect silence in this specific segment
    cmd = [
        'ffmpeg',
        '-i', input_audio,
        '-af', f'silencedetect=noise={silence_threshold}dB:d=0.1',
        '-f', 'null',
        '-'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stderr
    
    # Get duration of segment
    duration_cmd = [
        'ffprobe',
        '-v', 'error',
        '-show_entries', 'format=duration',
        '-of', 'default=noprint_wrappers=1:nokey=1',
        input_audio
    ]
    duration_result = subprocess.run(duration_cmd, capture_output=True, text=True)
    segment_duration = float(duration_result.stdout.strip())
    
    # Parse silence positions
    silence_starts = re.findall(r'silence_start: ([\d\.]+)', output)
    silence_ends = re.findall(r'silence_end: ([\d\.]+)', output)
    
    # Determine trim points
    trim_start = 0.0
    trim_end = segment_duration
    
    # If silence starts at 0, trim from the end of that silence
    if silence_starts and float(silence_starts[0]) == 0.0:
        trim_start = float(silence_ends[0]) if silence_ends else 0.0
    
    # If silence ends at duration, trim to the start of that silence
    if silence_ends:
        last_silence_end = float(silence_ends[-1])
        if abs(last_silence_end - segment_duration) < 0.01:  # Within 10ms
            trim_end = float(silence_starts[-1]) if silence_starts else segment_duration
    
    # If trimming would remove everything, keep the original
    if trim_start >= trim_end:
        cmd = ['cp', input_audio, output_audio]
        subprocess.run(cmd)
        return True
    
    # Apply trim using ffmpeg
    trim_duration = trim_end - trim_start
    cmd = [
        'ffmpeg',
        '-y',
        '-i', input_audio,
        '-ss', str(trim_start),
        '-t', str(trim_duration),
        '-c', 'copy',
        output_audio
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def extract_sound_segment(video_path, start_time, end_time, output_path):
    """
    Extract a sound segment from video.
    """
    duration = end_time - start_time
    cmd = [
        'ffmpeg',
        '-y',
        '-i', video_path,
        '-ss', str(start_time),
        '-t', str(duration),
        '-vn',  # No video
        '-acodec', 'pcm_s16le',  # PCM 16-bit little-endian
        '-ar', '44100',  # 44.1kHz sample rate
        '-ac', '2',  # Stereo
        output_path
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def extract_frame(video_path, timestamp, output_path):
    """
    Extract a single frame at the given timestamp.
    """
    cmd = [
        'ffmpeg',
        '-y',
        '-ss', str(timestamp),
        '-i', video_path,
        '-vframes', '1',
        '-q:v', '2',
        output_path
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def process_video(video_path, output_dir, silence_threshold=-50, min_silence_duration=0.5):
    """
    Process video: extract sounds split by silence, trim silence, and extract frames.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing video: {video_path}")
    print(f"Output directory: {output_dir}")
    
    # Detect silences
    print("Detecting silences...")
    silences = detect_silences(video_path, silence_threshold, min_silence_duration)
    print(f"Found {len(silences)} silence periods")
    
    # Get sound segments
    segments = get_sound_segments(video_path, silences)
    print(f"Found {len(segments)} sound segments")
    
    processed = 0
    
    for i, (start_time, end_time) in enumerate(segments):
        # Generate random ID for this sound
        random_id = str(uuid.uuid4())[:8]
        
        # Format times for filename
        start_formatted = f"{start_time:.3f}"
        end_formatted = f"{end_time:.3f}"
        
        # Create temporary file for initial extraction
        temp_audio = output_dir / f"temp_segment_{i}.wav"
        
        # Final audio file name
        audio_filename = f"{start_formatted}-{end_formatted}_{random_id}.wav"
        audio_path = output_dir / audio_filename
        
        print(f"\nProcessing segment {i+1}/{len(segments)}: {start_formatted}s - {end_formatted}s")
        
        # Extract sound segment
        if extract_sound_segment(video_path, start_time, end_time, str(temp_audio)):
            # Trim silence
            if trim_silence_from_segment(str(temp_audio), str(audio_path), silence_threshold):
                print(f"  Audio saved: {audio_filename}")
                
                # Extract frame at midpoint
                midpoint = start_time + (end_time - start_time) / 2
                frame_filename = f"{random_id}.jpg"
                frame_path = output_dir / frame_filename
                
                if extract_frame(video_path, midpoint, str(frame_path)):
                    print(f"  Frame saved: {frame_filename} (at {midpoint:.3f}s)")
                    processed += 1
                else:
                    print(f"  Warning: Failed to extract frame")
            else:
                print(f"  Warning: Failed to trim silence")
        else:
            print(f"  Warning: Failed to extract segment")
        
        # Clean up temp file
        if temp_audio.exists():
            temp_audio.unlink()
    
    print(f"\nProcessing complete! Created {processed} sound/frame pairs")
    return processed


def main():
    parser = argparse.ArgumentParser(
        description='Extract sounds from video by silence, trim silence, and extract frames'
    )
    parser.add_argument('video', help='Input video file path')
    parser.add_argument('-o', '--output', default='output',
                        help='Output directory (default: output)')
    parser.add_argument('-t', '--threshold', type=float, default=-50,
                        help='Silence threshold in dB (default: -50)')
    parser.add_argument('-d', '--duration', type=float, default=0.5,
                        help='Minimum silence duration in seconds (default: 0.5)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    
    process_video(args.video, args.output, args.threshold, args.duration)


if __name__ == '__main__':
    main()
