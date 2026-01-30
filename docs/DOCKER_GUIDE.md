# Docker Setup Guide

## Quick Start

```bash
# 1. Build the container (ONLY ONCE - or when dependencies change)
./setup.sh

# 2. Run the container (your files are mounted, no rebuild needed!)
./run_docker.sh
```

## How It Works

### Container Architecture

The Docker image contains:
- TensorFlow 2.10 with GPU support
- CUDA libraries
- Python packages (openl3, librosa, soundfile, umap-learn, scikit-learn, etc.)
- Pre-downloaded OpenL3 model weights (~100MB)

**You only need to rebuild when:**
- Dependencies change (requirements.txt)
- Base image needs updating
- OpenL3 model configuration changes

### Volume Mounts

Your files are **mounted as volumes**, so you can edit freely:
- ✅ Edit `group.py` → just re-run (no rebuild)
- ✅ Edit `index.html` → just re-run (no rebuild)
- ✅ Edit `.env` → just re-run (no rebuild)
- ✅ Add/remove audio files → just re-run (no rebuild)

**Key line in run_docker.sh:**
```bash
-v "$PWD:/app"  # Mounts entire project directory
```

This makes changes on your computer immediately visible in the container.

## Commands

### Build the image
```bash
./setup.sh
# Or manually:
docker build -t SoundSort:latest .
```

### Run with the script
```bash
./run_docker.sh
```

### Run manually
```bash
docker run -it --rm \
  --gpus all \
  -v "$PWD:/app" \
  --env-file .env \
  -p 8000:8000 \
  SoundSort:latest \
  python group.py
```

### Run with docker-compose
```bash
# Start
docker-compose up

# Start in background
docker-compose up -d

# Stop
docker-compose down

# Rebuild (if dependencies changed)
docker-compose up --build
```

### Interactive shell (for debugging)
```bash
docker run -it --rm \
  --gpus all \
  -v "$PWD:/app" \
  --env-file .env \
  SoundSort:latest \
  bash
```

## Build Caching

Docker builds in **layers** that can be cached:

| Layer | Cached Until |
|-------|--------------|
| Base image (TensorFlow) | Never changes |
| System packages | Rarely changes |
| pip packages | requirements.txt changes |
| OpenL3 models | Model config changes |

### Build Times

| Scenario | Time |
|----------|------|
| First build (cold cache) | ~5 minutes |
| Rebuild (no changes) | ~5 seconds |
| Rebuild (requirements.txt changed) | ~2 minutes |
| Code changes | **instant** (no rebuild needed - mounted) |

### What Triggers Rebuilds?

| Change | Rebuild? | Time |
|--------|----------|------|
| Edit Python/HTML files | ❌ No | instant |
| Add audio files | ❌ No | instant |
| Change requirements.txt | ✅ Yes | ~2 min |
| Change Dockerfile | ✅ Yes | varies |

## Testing

### Test GPU access
```bash
./test_docker_gpu.sh
```

### Check GPU inside container
```bash
docker run --rm --gpus all nvidia/cuda:11.2.0-base-ubuntu20.04 nvidia-smi
```

## Cleanup

### Remove old containers/images
```bash
./docker_cleanup.sh
```

### Manual cleanup
```bash
# Stop all SoundSort containers
docker ps -a | grep SoundSort | awk '{print $1}' | xargs docker rm -f

# Remove SoundSort images
docker images | grep SoundSort | awk '{print $3}' | xargs docker rmi -f

# Clean up unused images
docker system prune -a
```

## Troubleshooting

### GPU not detected
```bash
# Check nvidia-docker runtime
docker run --rm --gpus all nvidia/cuda:11.2.0-base-ubuntu20.04 nvidia-smi

# Check your GPU
nvidia-smi
```

### Permission denied
```bash
# Add yourself to docker group
sudo usermod -aG docker $USER
# Then log out and back in
```

### Out of disk space
```bash
# Clean up Docker
docker system prune -a
```

### Port already in use
```bash
# Kill process on port 8000
lsof -ti:8000 | xargs kill -9
# Or use a different port in docker-compose.yml
```

## Advanced

### Pre-warming the Cache

Save image for offline use:
```bash
# Save to file
docker save SoundSort:latest | gzip > SoundSort.tar.gz

# Transfer to other machines
scp SoundSort.tar.gz remote-machine:

# Load on other machine
docker load < SoundSort.tar.gz
```

### Check layer sizes
```bash
docker history SoundSort:latest
```

## File Structure

```
.
├── Dockerfile              # Build instructions
├── docker-compose.yml      # Orchestration config
├── run_docker.sh          # Quick run script
├── setup.sh               # Build script
├── docker_cleanup.sh      # Cleanup script
├── test_docker_gpu.sh     # GPU test
├── .dockerignore          # Files to exclude from build
└── Your files (mounted)   # group.py, index.html, .env, cache/, audio_cache/
```

## Summary

- **Build once**: Creates runtime environment with all dependencies
- **Run many times**: Files mounted, no rebuild needed
- **Edit freely**: Changes visible immediately
- **Cache persists**: Between container runs
- **GPU acceleration**: For fast embedding generation
