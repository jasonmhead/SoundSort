# Enhanced Audio Tagging System

## Overview

We've implemented a comprehensive dual-tagging system that enriches the audio dataset with both filename-based and spectrogram-based tags.

## Features Implemented

### 1. Filename-Based Tag Extraction (`extract_filename_tags`)

**Location**: `group.py` lines 174-229

**What it does**:
- Extracts semantic tags from filename and directory path
- Handles various naming patterns:
  - Hyphen-separated: `bass-acoustic-forte-C2.wav` → `[bass, acoustic, forte]`
  - Underscore-separated: `bass_synthetic_033.wav` → `[bass, synthetic]`
  - Mixed: `dog_bark_23.wav` → `[dog, bark]`

**Filtering**:
- Removes purely numeric tokens
- Removes tokens that are >70% digits (like "033", "060")
- Removes musical note names (C2, F#4, Bb3, etc.)
- Removes common noise words (wav, mp3, test, master, etc.)
- Only keeps tokens with 3+ characters

**Example outputs**:
```
bass_synthetic_033-060-100.wav → [bass, synthetic]
keyboard_acoustic-bright-C4.wav → [acoustic, bright, keyboard]
dog_bark_23.wav → [bark, dog]
```

---

### 2. Spectrogram-Based Feature Analysis (`analyze_spectrogram_features`)

**Location**: `group.py` lines 232-431

**What it does**:
Analyzes audio waveform to extract rich acoustic characteristics using librosa.

#### **Numeric Features** (0.0 to 1.0 scale):
- **Brightness**: High-frequency energy ratio (normalized spectral centroid)
- **Warmth**: Low-frequency energy (bass + low-mid bands)
- **Noisiness**: Spectral flatness (0 = pure tone, 1 = white noise)
- **Percussiveness**: Onset strength (attack/transient energy)

#### **Frequency Tags** (based on 7-band energy analysis):
- `sub_bass` - Strong energy 20-60 Hz
- `bass_heavy` - Strong energy 60-250 Hz
- `mid_focused` - Strong energy 500-2000 Hz
- `bright` - Strong energy 4000-20000 Hz
- `dark` - Low brightness score (<30%)
- `airy` - Very high brightness (>70%)

#### **Texture Tags** (based on spectral shape):
- `tonal` - Low spectral flatness (<0.1) - musical/harmonic content
- `noisy` - High spectral flatness (>0.5) - noise/breath/percussion
- `textured` - Medium flatness (0.2-0.5) - complex timbre
- `rough` - High zero-crossing rate (>0.15)
- `harsh` - Wide spectral bandwidth
- `smooth` - Narrow spectral bandwidth

#### **Temporal Tags** (based on envelope):
- `percussive` - High onset strength (>2.0)
- `sustained` - Low onset strength (<0.5) - drone/pad
- `steady` - Consistent RMS energy
- `dynamic` - Varying RMS energy
- `decaying` - Energy drops >50% from start to end
- `growing` - Energy increases >50% from start to end

**Example outputs**:
```json
{
  "brightness": 0.72,
  "warmth": 0.15,
  "noisiness": 0.08,
  "percussiveness": 3.2,
  "frequency_tags": ["bright", "airy"],
  "texture_tags": ["tonal", "smooth"],
  "temporal_tags": ["percussive", "decaying"],
  "spectral_tags": ["airy", "bright", "decaying", "percussive", "smooth", "tonal"]
}
```

---

### 3. Cache Auto-Update System

**Location**: `group.py` lines 684-780

**What it does**:
Automatically detects missing spectral features in cached data and regenerates them without requiring full cache rebuild.

**Behavior**:
1. On cache load, checks if `spectral_features` field exists
2. If missing, loads each audio file and analyzes it
3. Updates cache with:
   - `spectral_features`: Full feature dictionary
   - `spectral_tags`: Descriptive tags from spectral analysis
   - `filename_tags`: Tags extracted from filename
   - `tags`: Combined list (filename + spectral tags)
4. Deletes `soundsort_data.json` to force UI regeneration
5. Saves updated cache

**Benefits**:
- No need to rebuild OpenL3 embeddings (expensive!)
- Only analyzes missing features
- Backward compatible with old cache files

---

### 4. UI Enhancements

**Location**: `index.html` lines 453-525

**What's new**:

#### **Audio Characteristics Section**
Visual progress bars for:
- Brightness (cyan bar)
- Warmth (orange bar)
- Noisiness (green bar)
- Percussiveness (purple bar, scaled)

#### **Spectral Tags**
- Dark blue background tags
- Show computed audio characteristics
- Examples: `bright`, `bass_heavy`, `percussive`, `tonal`

#### **Filename Tags**
- Dark purple background tags
- Show tags extracted from filename/path
- Examples: `bass`, `synthetic`, `keyboard`

#### **All Tags**
- Combined list of both tag types
- Used for filtering and search
- Appears in main tag cloud on left panel

---

## Data Structure

### Meta Entry (in cache/meta.json)
```json
{
  "name": "bass_synthetic_033-060-100.wav",
  "path": "/app/inst_test/nsynth-test.jsonwav/nsynth-test/audio/bass_synthetic_033-060-100.wav",
  "spec": "base64_encoded_spectrogram...",
  "audio": "audio_0.wav",
  "tags": ["bass", "synthetic", "bright", "tonal", "percussive"],
  "filename_tags": ["bass", "synthetic"],
  "spectral_tags": ["bright", "tonal", "percussive"],
  "spectral_features": {
    "brightness": 0.72,
    "warmth": 0.15,
    "noisiness": 0.08,
    "percussiveness": 3.2,
    "frequency_tags": ["bright", "airy"],
    "texture_tags": ["tonal", "smooth"],
    "temporal_tags": ["percussive", "decaying"],
    "spectral_tags": ["airy", "bright", "decaying", "percussive", "smooth", "tonal"]
  },
  "music_tags": {
    "voice_instrumental": "instrumental",
    "voice_score": 0.67,
    "instruments": [...]
  }
}
```

---

## Usage Examples

### For NSynth Dataset
Files like `bass_synthetic_033-060-100.wav` will get:
- Filename tags: `[bass, synthetic]`
- Spectral tags: Auto-detected based on actual audio content
- Combined tags used for clustering and search

### For ESC-50 Dataset
Files like `1-100032-A-0.wav` in folder `dog/` will get:
- Filename tags: `[dog]` (from folder name)
- Spectral tags: `[bright, percussive, decaying]` (if it's a bark)
- Rich characteristics for differentiating similar sounds

---

## Testing

To test with NSynth dataset:
```bash
# Make sure .env has:
SOUND_DIR=/app/inst_test/nsynth-test.jsonwav/nsynth-test/audio

# Run Docker
./run_docker.sh

# Expected behavior:
# 1. If cache exists for different SOUND_DIR → invalidate & rebuild
# 2. If cache exists but missing spectral features → auto-generate them
# 3. New files → full analysis with both tagging systems
```

Open http://localhost:8000/index.html and click on any point to see:
- Audio Characteristics with progress bars
- Spectral Tags (blue background)
- Filename Tags (purple background)
- All combined tags in the tag cloud

---

## Benefits

1. **Richer metadata**: Combines human-readable filename info with computed audio features
2. **Better clustering**: More semantic tags help group similar sounds
3. **Dataset insights**: Spectral features reveal audio characteristics not obvious from filenames
4. **Flexible filtering**: Search by filename OR audio characteristics
5. **Automatic**: No manual tagging required
6. **Efficient**: Uses cached embeddings, only computes new features when needed

---

## Future Enhancements

Potential improvements:
1. Add pitch detection (fundamental frequency)
2. Detect rhythmic patterns (tempo, beat)
3. More sophisticated instrument detection (use Essentia TensorFlow models)
4. Harmonic/inharmonic ratio
5. Transient/steady-state ratio
6. Spectral entropy
7. MFCC-based similarity
8. Export feature vectors for ML training
