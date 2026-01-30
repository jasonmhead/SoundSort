# Complete Feature Summary - SoundSort

## All Features Implemented

### ✅ 1. Dual-Tagging System
- **Filename tags**: Extract semantic info from file/folder names
- **Spectral tags**: Analyze audio to compute characteristics
- Tags combined for richer metadata and better clustering

### ✅ 2. Smart Cache Management
- **Original filenames preserved** in `audio_cache/`
- **Modification time tracking** - only rebuild when files change
- **Smart invalidation** - detects directory changes, new files, modified files
- **Backward compatible** with old cache format

### ✅ 3. Configurable Sampling
- **RANDOM_SAMPLE = 0**: Sequential (deterministic, same files each run)
- **RANDOM_SAMPLE = 1**: Random (explores different subsets)
- Easy 0/1 toggle at top of file

### ✅ 4. Configurable Audio Thresholds
**50+ tunable parameters** in `group.py` (lines 48-91) including:
- Frequency band energy thresholds
- Brightness/darkness detection
- Texture classification (tonal, noisy, textured)
- Temporal pattern detection (percussive, sustained, decaying)
- Voice detection parameters

### ✅ 5. Advanced UI Filtering

#### **Slider Filters**
- Brightness (0-100%)
- Warmth (0-100%)  
- Noisiness (0-100%)
- Percussiveness (0-5.0)

#### **Tag Filters**
- Click any tag in sidebar to filter
- Click tags in detail panel to add to filter
- Spectral tags (blue background)
- Filename tags (purple background)
- All tags combined

#### **Active Filter Display**
- Shows current filters as removable chips
- Click ✕ to remove individual filters
- "Clear All Filters" button

#### **Filter Combination**
All filters work together (AND logic):
- Tag filters + characteristic sliders
- Multiple tags simultaneously
- Search + filters

---

## Configuration Quick Reference

### Basic Settings (group.py lines 13-32)
```python
MAX_FILES = 200           # Number of files to process
RANDOM_SAMPLE = 1         # 0=sequential, 1=random
SAMPLE_SECONDS = 2.0      # Audio clip length
SAMPLE_RATE = 48000       # Sample rate
OPENL3_EMBEDDING_SIZE = 6144  # 512 or 6144
N_CLUSTERS = 8            # Number of groups
```

### Audio Threshold Examples (group.py lines 48-91)
```python
# Make "bright" tag appear more/less often
FREQ_BRIGHT_HIGH_THRESHOLD = 0.20   # Lower = more sounds tagged "bright"

# Adjust percussive detection
TEMPORAL_PERCUSSIVE_ONSET_THRESHOLD = 2.0  # Lower = more tagged "percussive"

# Tune voice detection
VOICE_CENTROID_MIN = 1000    # Minimum Hz for voice range
VOICE_CENTROID_MAX = 4000    # Maximum Hz for voice range
```

---

## Usage Examples

### Example 1: Find Bright Percussive Sounds
1. Open http://localhost:8000/index.html
2. Move "Brightness" slider to 70%
3. Move "Percussiveness" slider to 60%
4. Click "percussive" tag in sidebar
5. Result: Only bright, percussive sounds visible

### Example 2: Explore Bass-Heavy Sounds
1. Click "bass_heavy" tag (or "bass" filename tag)
2. Adjust "Warmth" slider to 40%
3. Result: Bass-heavy sounds with low-frequency energy

### Example 3: Click-to-Filter Workflow
1. Click a sound point
2. View detail panel
3. Click any spectral tag (e.g., "tonal")
4. Click filename tag (e.g., "synthetic")
5. Close panel - only sounds matching both tags shown
6. Click chip ✕ to remove filter

### Example 4: Search + Filter
1. Type "keyboard" in search
2. Click "bright" tag
3. Result: Bright keyboard sounds

---

## File Structure Summary

### Configuration Files
- `.env` - SOUND_DIR path
- `group.py` (lines 13-91) - All configuration settings

### Cache Files (auto-generated)
```
cache/
  embeddings.npy    # OpenL3 embeddings (6144-dim)
  umap.npy          # 2D coordinates
  clusters.npy      # Cluster assignments
  meta.json         # File metadata + tags + features

audio_cache/
  bass_synthetic_033.wav     # Original filename preserved
  keyboard_acoustic.wav      # Easy to identify
  dog_bark_23.wav
```

### Data Structure (cache/meta.json)
```json
{
  "name": "bass_synthetic_033.wav",
  "path": "/app/inst_test/.../bass_synthetic_033.wav",
  "mtime": 1706654321.123,
  "audio": "bass_synthetic_033.wav",
  "tags": ["bass", "synthetic", "bright", "tonal"],
  "filename_tags": ["bass", "synthetic"],
  "spectral_tags": ["bright", "tonal", "percussive"],
  "spectral_features": {
    "brightness": 0.72,
    "warmth": 0.15,
    "noisiness": 0.08,
    "percussiveness": 3.2,
    "frequency_tags": ["bright", "airy"],
    "texture_tags": ["tonal", "smooth"],
    "temporal_tags": ["percussive", "decaying"]
  },
  "music_tags": {
    "voice_instrumental": "instrumental",
    "voice_score": 0.33,
    "instruments": [
      {"label": "high_pitched", "score": 0.7},
      {"label": "percussive", "score": 0.6}
    ]
  }
}
```

---

## Workflow Summary

### First Run (Full Processing)
```
./run_docker.sh
→ Scans SOUND_DIR
→ Samples files (random or sequential)
→ Loads OpenL3 model
→ Generates embeddings (1-2 sec per file)
→ Analyzes spectrograms
→ Extracts tags
→ Runs UMAP + clustering
→ Saves cache
→ Generates soundsort_data.json
→ Serves UI on port 8000
```

### Subsequent Runs (Cache Hit)
```
./run_docker.sh
→ Scans SOUND_DIR
→ Checks cache validity
→ ✓ Same files, no changes
→ Loads cached embeddings (<1 sec)
→ Serves UI on port 8000
```

### Cache Invalidation Triggers
- SOUND_DIR changed
- Files added/removed
- Files modified (mtime changed)
- Random sampling (different files selected)

---

## UI Feature Guide

### Left Panel
- **Search box**: Type to filter by name/tag/group
- **Clear All Filters**: Reset everything
- **Active Filters**: Shows current filters as chips
- **Audio Characteristics**: 4 sliders for numeric filtering
- **Tags**: Click to filter by tag
- **Groups**: Legend with cluster colors

### Main Plot
- **Hover**: Play audio preview
- **Click**: Open detail panel
- **Zoom**: Mouse wheel or click-drag
- **Pan**: Shift + click-drag
- **Opacity**: Faded = filtered out

### Detail Panel (Right Side)
- **File info**: Name, path, group, ID
- **Predicted Tags**: Click to filter
- **Audio Characteristics**: Progress bars + values
- **Spectral Tags**: Click to filter (blue)
- **Filename Tags**: Click to filter (purple)
- **Music Analysis**: Voice/instrumental + instruments
- **Nearest Neighbors**: Click to jump to similar sound
- **Spectrogram**: Visual representation
- **Audio Player**: Play full clip
- **All Tags**: Combined list (click to filter)

---

## Performance Notes

**Processing Time**:
- ~1-2 seconds per file (OpenL3 + analysis)
- 200 files = ~5-7 minutes first run
- Cache hit = <1 second load

**Recommendations**:
- Start with `MAX_FILES = 50` for testing
- Use `RANDOM_SAMPLE = 0` during development
- Increase `MAX_FILES` for production
- Use `RANDOM_SAMPLE = 1` to explore dataset variety

---

## Customization Tips

### Make More Sounds "Bright"
```python
FREQ_BRIGHT_HIGH_THRESHOLD = 0.15  # Lower from 0.20
BRIGHTNESS_AIRY_THRESHOLD = 0.65   # Lower from 0.70
```

### Detect More Percussive Sounds
```python
TEMPORAL_PERCUSSIVE_ONSET_THRESHOLD = 1.5  # Lower from 2.0
```

### Stricter Tonal Classification
```python
TEXTURE_TONAL_THRESHOLD = 0.05  # Lower from 0.10
```

### More Aggressive Voice Detection
```python
VOICE_SCORE_THRESHOLD = 0.4  # Lower from 0.5
VOICE_CENTROID_MIN = 800     # Widen range
VOICE_CENTROID_MAX = 5000
```

---

## Troubleshooting

### Cache Not Updating
- Check `FORCE_REBUILD = True` in group.py
- Delete `cache/` and `audio_cache/` directories
- Verify SOUND_DIR path is correct

### No Spectral Tags Appearing
- Lower thresholds in config (lines 48-91)
- Check console for errors
- Verify audio files load correctly

### Filters Not Working
- Clear browser cache
- Check browser console for JavaScript errors
- Verify soundsort_data.json was regenerated

### Sliders Not Filtering
- Ensure spectral_features exist in data
- Check that cache was regenerated after code changes
- Verify files have numeric feature values

---

## Documentation Files

- `FEATURE_SUMMARY.md` - User-friendly overview
- `TAGGING_SYSTEM.md` - Technical tagging details
- `CACHE_SYSTEM.md` - Cache management details
- `CHANGES.md` - Change log
- `UPDATE_SOUND_DIR.md` - Directory setup guide
- This file - Complete reference

---

## No Docker Rebuild Needed!

All changes are in `.py` and `.html` files mounted as volumes.

Just run:
```bash
./run_docker.sh
```

Changes apply immediately!

---

## Summary of Improvements

✅ **Dual tagging** - Filename + spectral analysis
✅ **Smart caching** - Modification time tracking
✅ **Preserved filenames** - Easy audio_cache tracking
✅ **Configurable sampling** - Random vs sequential
✅ **50+ tunable thresholds** - Fine-tune tag detection
✅ **Advanced filtering** - Sliders + tag clicks
✅ **Click-to-filter** - Tags in detail panel clickable
✅ **Active filter display** - See what's active
✅ **Combined filters** - All filters work together
✅ **Clear separation** - Spectral vs filename tags

🎉 **Complete audio exploration and filtering system!**
