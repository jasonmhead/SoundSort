# UI Server - Standalone Mode

## Overview

After generating your SoundSort with Docker, you can view it without Docker using the lightweight `ui_server.py`. This server only serves the UI and cached data - no heavy dependencies required!

## Quick Start

```bash
# After running processing in Docker, just run:
python3 ui_server.py

# Custom port
python3 ui_server.py 8080
```

That's it! Your browser will open automatically at `http://localhost:8000/index.html`

## Workflow

### Step 1: Generate Data (Docker - One Time)

Use Docker for the heavy processing that requires GPU and libraries:

```bash
# Set your configuration in .env
SOUND_DIR=/path/to/audio
JUST_LOAD_UI=false

# Run processing in Docker
docker run -it --rm --gpus all \
  -v $(pwd):/app \
  --env-file .env \
  SoundSort:latest \
  python group.py
```

This generates:
- `soundsort_data.json` - The visualization data
- `cache/` - Embeddings, UMAP coordinates, clusters
- `audio_cache/` - Resampled audio files for preview
- `index.html` - The UI (if not already present)

### Step 2: View UI (No Docker Needed!)

```bash
# Use the standalone UI server
python3 ui_server.py
```

No Docker, no dependencies, instant startup!

### Step 3: Regenerate UI Only (Optional)

If you just want to tweak UI generation (colors, clustering, etc.):

```bash
# Update .env
JUST_LOAD_UI=false
SKIP_AUDIO_IF_CACHED=true

# Quick regeneration in Docker (uses cached audio)
docker run -it --rm \
  -v $(pwd):/app \
  --env-file .env \
  SoundSort:latest \
  python group.py

# Or for fastest UI-only regeneration:
JUST_LOAD_UI=true
# Then run docker command above
```

Then view with: `python3 ui_server.py`

## Files Structure

### Required Files (for UI viewing)
```
.
├── ui_server.py          # Standalone UI server ← NEW!
├── index.html         # UI interface
├── soundsort_data.json    # Visualization data (generated)
└── static/
    └── js/
        └── plotly.min.js # Plotly library (local)
```

### Optional Files
```
├── audio_cache/          # Audio files for hover preview
│   ├── file1.wav
│   ├── file2.wav
│   └── ...
└── cache/                # Processing cache (not needed for viewing)
    ├── embeddings.npy
    ├── umap_2d.npy
    ├── clusters.npy
    └── meta.json
```

## Features

### What ui_server.py Does
✅ Serves the SoundSort UI  
✅ Serves `/api/data` endpoint for soundsort_data.json  
✅ Serves static files (JS, CSS, images)  
✅ Serves audio_cache for audio preview  
✅ Auto-opens browser  
✅ Clean logging (no spam)  
✅ Checks for required files on startup  

### What It Doesn't Do
❌ No processing (use Docker for that)  
❌ No GPU/ML libraries needed  
❌ No heavy dependencies  
❌ No Docker overhead  

## Comparison: serve.py vs ui_server.py

### serve.py (Original)
- General purpose HTTP server
- Opens browser to index.html
- Minimal file checking
- Basic logging

### ui_server.py (New)
- Purpose-built for SoundSort UI
- Checks for required files on startup
- Better error messages
- Warns if audio_cache is empty
- Cleaner logging
- More helpful error handling
- Same functionality, better UX

**Recommendation:** Use `ui_server.py` - it's the improved version!

## Troubleshooting

### "soundsort_data.json not found"
**Problem:** No data file generated yet  
**Solution:** Run processing first in Docker

### "audio_cache is empty"
**Problem:** No audio files for preview  
**Solution:** Run full processing once (not with JUST_LOAD_UI=true)  
**Note:** Audio preview is optional - UI works fine without it

### "Port already in use"
**Problem:** Another server is running on port 8000  
**Solution:** Use a different port: `python3 ui_server.py 8080`

### "Missing static/js/plotly.min.js"
**Problem:** Plotly library not downloaded  
**Solution:** 
```bash
mkdir -p static/js
curl -L -o static/js/plotly.min.js https://cdn.plot.ly/plotly-2.27.0.min.js
```
(Or it should already be there from the PLOTLY_LOCAL setup)

## Advanced Usage

### Share Your SoundSort

The UI is completely self-contained. To share:

```bash
# Create a package
tar -czf SoundSort-package.tar.gz \
  ui_server.py \
  index.html \
  soundsort_data.json \
  audio_cache/ \
  static/

# Send to colleague
# They just need Python 3.6+ to run:
python3 ui_server.py
```

### Run on a Server

```bash
# Run on all interfaces (accessible from network)
# Edit ui_server.py line with TCPServer:
# Change ("", port) to ("0.0.0.0", port)

python3 ui_server.py 8000
# Access from other machines: http://your-ip:8000/index.html
```

### Multiple soundsorts

Keep different soundsorts in separate directories:

```bash
project/
├── dataset1/
│   ├── ui_server.py
│   ├── soundsort_data.json
│   └── index.html
└── dataset2/
    ├── ui_server.py
    ├── soundsort_data.json
    └── index.html

# Run different servers
cd dataset1 && python3 ui_server.py 8000 &
cd dataset2 && python3 ui_server.py 8001 &
```

## Performance

- **Startup:** Instant (~0.1s)
- **Memory:** ~10-20 MB
- **CPU:** Negligible
- **Port:** Configurable (default 8000)

Compare to Docker:
- Docker startup: ~5-10 seconds
- Docker memory: ~2-4 GB
- Docker overhead: GPU passthrough, volume mounting, etc.

## Summary

✅ **Use Docker for:** Processing (group.py)  
✅ **Use ui_server.py for:** Viewing results  

This separation gives you:
- Fast iteration on the UI
- No Docker overhead when just viewing
- Easy sharing of results
- Simple Python 3 requirement for viewers

The heavy lifting (audio processing, embeddings, ML) happens once in Docker. After that, viewing is instant and lightweight!
