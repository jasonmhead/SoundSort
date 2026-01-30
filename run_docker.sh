#!/bin/bash
# Build and run the SoundSort system with GPU support

set -e

echo "╔════════════════════════════════════════════╗"
echo "║     SoundSortSS      ║"
echo "╚════════════════════════════════════════════╝"
echo ""

# Check if we need to clear cache (detect old cache format)
echo "[SoundSort] Checking cache validity..."
if [ -f "cache/meta.json" ]; then
    # Use Python to check if cache has new required fields
    CACHE_VALID=$(python3 -c "
import json
import sys
try:
    with open('cache/meta.json') as f:
        meta = json.load(f)
    if meta and 'spectral_features' in meta[0]:
        sf = meta[0]['spectral_features']
        if 'raw_values' not in sf:
            print('invalid')
            sys.exit(0)
    print('valid')
except:
    print('invalid')
" 2>/dev/null || echo "invalid")
    
    if [ "$CACHE_VALID" = "invalid" ]; then
        echo "[SoundSort] ⚠ Old cache format detected - clearing automatically..."
        
        # Try to remove cache (may need sudo)
        if rm -rf cache/ audio_cache/ soundsort_data.json 2>/dev/null; then
            echo "[SoundSort] ✓ Cache cleared successfully"
        else
            echo "[SoundSort] ⚠ Permission denied - attempting with sudo..."
            sudo rm -rf cache/ audio_cache/ soundsort_data.json
            echo "[SoundSort] ✓ Cache cleared successfully (with sudo)"
        fi
    else
        echo "[SoundSort] ✓ Cache is valid"
    fi
else
    echo "[SoundSort] No existing cache found"
fi
echo ""

echo "[SoundSort] Checking for Docker image..."
if ! docker image inspect soundsort:latest &> /dev/null; then
    echo "[SoundSort] Image not found. Building..."
    docker build -t soundsort:latest .
else
    echo "[SoundSort] ✓ Image found"
fi

echo ""
echo "[SoundSort] Loading SOUND_DIR from .env file..."
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
    echo "[SoundSort] SOUND_DIR: $SOUND_DIR"
else
    echo "[SoundSort] ⚠ WARNING: .env file not found!"
fi
echo ""

echo "[SoundSort] Starting analysis and web server..."
echo "[SoundSort] Press Ctrl+C to stop"
echo "════════════════════════════════════════════"
echo ""

docker run -it --rm \
  --gpus all \
  -v "$PWD:/app" \
  --env-file .env \
  -e TF_FORCE_GPU_ALLOW_GROWTH=true \
  -p 8000:8000 \
  soundsort:latest \
  bash -c "python group.py && python serve.py"
