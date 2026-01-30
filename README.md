# SoundSort

Interactive audio analysis and visualization using neural network embeddings.

[![Python](https://img.shields.io/badge/python-3.6+-blue.svg)](https://python.org)
[![Docker](https://img.shields.io/badge/docker-required-blue.svg)](https://docker.com)
[![GPU](https://img.shields.io/badge/GPU-optional-green.svg)]()
[![License](https://img.shields.io/badge/license-Unlicense-blue.svg)](https://unlicense.org/)

SoundSort analyzes audio collections using deep learning embeddings (OpenL3), projects them into an interactive 2D map with UMAP, and clusters similar sounds for exploration.

![Main UI Overview](ui.jpg)

## UI Layout

The left sidebar (scrolled down) provides group filtering controls, including percentile sliders for audio characteristics (brightness, warmth, noisiness, percussiveness) and harmonic analysis.

![Left Sidebar Navigation](left_sidebar.jpg)

## Features

- **Neural Embeddings**: OpenL3 audio representations for semantic similarity
- **Interactive 2D Map**: UMAP projection with Plotly visualization
- **Smart Clustering**: K-Means groups similar sounds automatically
- **Dual Tagging**: Filename tags + spectral analysis tags
- **Audio Preview**: Hover to play, click for detailed metadata
- **Advanced Filtering**: By tags, groups, and audio characteristics
- **GPU Acceleration**: TensorFlow GPU support for fast processing
- **Smart Caching**: Tracks file modifications, only rebuilds when needed

## Demo Video

Watch `demo.mp4` to see SoundSort in action - demonstrating the interactive 2D audio map, clustering, and exploration features.

To extract audio samples from the demo for processing:

```bash
cd data_processing
python extract_samples_from_video.py ../demo.mp4
```

## Quick Start

```bash
# 1. Configure
echo "SOUND_DIR=/path/to/your/audio" > .env

# 2. Build (one time)
./setup.sh

# 3. Process (Docker with GPU)
./run_docker.sh

# 4. View (Python only, no Docker!)
python3 ui_server.py
```

Open http://localhost:8000/index.html automatically.

## How It Works

```
Audio Files → OpenL3 Embeddings → UMAP → Clusters → Interactive Web UI
```

1. **Processing** (Docker): Generate embeddings, run UMAP, cluster
2. **Caching**: Store embeddings and metadata for fast reloads
3. **Viewing** (Python): Serve interactive web UI

## Installation

### Requirements

**For Processing:**
- Docker with GPU support (nvidia-docker)
- NVIDIA GPU (recommended) or CPU fallback
- ~5GB disk space

**For Viewing:**
- Python 3.6+ (standard library only)
- Processed SoundSort data

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/SoundSort.git
cd SoundSort

# Create configuration
cp .env.example .env
# Edit .env with your audio directory

# Build Docker image
./setup.sh
```

## Usage

### First Run - Full Processing

```bash
# Process your audio collection
./run_docker.sh
```

### View Results (No Docker!)

```bash
# After processing, view anytime
python3 ui_server.py
```

### Quick Iteration

```bash
# Edit .env
JUST_LOAD_UI=true

# Regenerate UI only (~5 seconds)
./run_docker.sh
python3 ui_server.py
```

### Re-cluster Only

```bash
# Skip audio processing, recalculate clusters
SKIP_AUDIO_IF_CACHED=true
./run_docker.sh
```

## Configuration

### Environment Variables (.env)

```bash
# Required
SOUND_DIR=/path/to/audio/files

# Processing Modes
JUST_LOAD_UI=true              # UI only, skip processing
SKIP_AUDIO_IF_CACHED=true      # Re-cluster from cache
FORCE_REBUILD=true             # Force complete rebuild

# Performance
DEFER_SPECTROGRAMS=true        # 50-70% faster
SKIP_PITCH_DETECTION=true      # 20-30% faster
USE_PARALLEL=true              # Multi-core processing
NUM_WORKERS=4                  # 0 = auto

# OpenL3 Settings (in group.py)
MAX_FILES=200                  # Files to process
RANDOM_SAMPLE=1                # 0=sequential, 1=random
OPENL3_EMBEDDING_SIZE=6144     # 512 or 6144
N_CLUSTERS=16                  # Number of clusters
```

## File Structure

```
├── group.py              # Main processing script
├── ui_server.py          # Standalone UI server ⭐
├── serve.py              # Alternative server
├── index.html         # Web interface
├── soundsort_data.json    # Generated data
├── .env                  # Configuration
├── cache/                # Processing cache
│   ├── embeddings.npy    # Neural embeddings
│   ├── umap.npy          # 2D coordinates
│   ├── clusters.npy      # Cluster assignments
│   └── meta.json         # Metadata & tags
├── audio_cache/          # Audio previews
└── static/js/            # Web assets
```

## Documentation

- **[Docker Setup](DOCKER_GUIDE.md)** - Docker configuration and troubleshooting
- **[UI Server](docs/UI_SERVER.md)** - Standalone server guide
- **[Complete Guide](docs/COMPLETE_GUIDE.md)** - Feature reference
- **[Cache System](docs/CACHE_SYSTEM.md)** - Cache management
- **[Tagging System](docs/TAGGING_SYSTEM.md)** - Dual tagging details
- **[Instrument Classification](docs/INSTRUMENT_CLASSIFICATION.md)** - Advanced features
- **[Changelog](docs/RECENT_CHANGES.md)** - Recent updates

## Performance

| Mode | Time | Description |
|------|------|-------------|
| Full Processing | 10-30 min | Everything from scratch |
| Re-cluster | ~2 min | UMAP + clusters only |
| UI Only | ~5 sec | Regenerate UI |
| View | Instant | Serve existing data |

## Architecture

### Technology Stack

- **Embeddings**: OpenL3 (6144-dim audio representations)
- **Dimensionality Reduction**: UMAP
- **Clustering**: K-Means
- **Web UI**: Plotly.js + vanilla JavaScript
- **Processing**: Python + TensorFlow
- **Deployment**: Docker (processing), Python stdlib (viewing)

### Processing Pipeline

```python
# 1. Load audio
y, sr = librosa.load(audio_file)

# 2. Generate embeddings (OpenL3)
embedding = openl3.get_audio_embedding(y, sr)

# 3. Dimensionality reduction (UMAP)
coords = umap.UMAP().fit_transform(embeddings)

# 4. Cluster (K-Means)
clusters = KMeans(n_clusters=16).fit_predict(embeddings)

# 5. Extract tags
filename_tags = extract_filename_tags(path)
spectral_tags = analyze_spectrogram(y, sr)

# 6. Generate interactive visualization
soundsort_data = generate_visualization(coords, clusters, tags)
```

## Troubleshooting

### Common Issues

**"soundsort_data.json not found"**
```bash
# Run processing first
./run_docker.sh
```

**"audio_cache is empty"**
- Audio preview requires full processing (not JUST_LOAD_UI)

**"Port already in use"**
```bash
python3 ui_server.py 8080  # Different port
```

**GPU not detected**
```bash
./test_docker_gpu.sh
nvidia-smi
```

## Contributing

Contributions welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

## License

This is free and unencumbered software released into the public domain.

For more information, please refer to <https://unlicense.org/>

## Acknowledgments

- OpenL3 by MIT Media Lab
- UMAP by McInnes et al.
- Plotly.js for visualization

## Attribution

Repo compiled by **Jason Head** - [JasonMHead.com](https://JasonMHead.com)

---

**Quick Links:** [Setup](#installation) | [Usage](#usage) | [Docs](#documentation) | [Issues](../../issues)
