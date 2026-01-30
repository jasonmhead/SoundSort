# Sound Extraction Tool

Extract sounds from video files, split by silence, trim silence, and extract corresponding video frames.

## Usage

```bash
python extract_samples_from_video.py <video_file> [options]
```

## Options

- `-o, --output`: Output directory (default: `output`)
- `-t, --threshold`: Silence threshold in dB (default: `-50`)
- `-d, --duration`: Minimum silence duration in seconds (default: `0.5`)

## Output Format

- **Audio files**: `[start_time]-[end_time]_[random_id].wav`
  - Example: `1.234-5.678_a1b2c3d4.wav`
- **Frame files**: `[random_id].jpg`
  - Example: `a1b2c3d4.jpg` (frame extracted at midpoint of time period)

The random ID associates each sound file with its corresponding frame.

## Examples

```bash
# Basic usage
python extract_samples_from_video.py video.mp4

# Custom output directory
python extract_samples_from_video.py video.mp4 -o ./sounds

# More sensitive silence detection
python extract_samples_from_video.py video.mp4 -t -40 -d 0.3

# Less sensitive silence detection (requires longer silence)
python extract_samples_from_video.py video.mp4 -t -60 -d 1.0
```

## Requirements

- ffmpeg
- ffprobe
- Python 3.6+

## How It Works

1. Analyzes video audio for silent periods using ffmpeg's silencedetect filter
2. Splits audio into segments between silence periods
3. Extracts each segment and trims leading/trailing silence
4. Extracts a video frame at the midpoint of each segment's time period
5. Names files with timestamps and matching random IDs for easy association

## License

This is free and unencumbered software released into the public domain.

For more information, please refer to <https://unlicense.org/>