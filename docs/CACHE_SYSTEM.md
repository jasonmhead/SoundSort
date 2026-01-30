# Smart Cache Invalidation System

## Overview

The cache system now intelligently tracks individual files and only rebuilds when necessary, preserving expensive OpenL3 embeddings whenever possible.

---

## Key Improvements

### 1. **Preserved Source Filenames**

**Before**:
```
audio_cache/audio_0.wav
audio_cache/audio_1.wav
audio_cache/audio_2.wav
```

**After**:
```
audio_cache/bass_synthetic_033-060-100.wav
audio_cache/keyboard_acoustic_bright.wav
audio_cache/dog_bark_23.wav
```

**Benefits**:
- Easy to identify which cached audio belongs to which source
- Can manually inspect/verify audio_cache contents
- Debugging is much easier
- No need to cross-reference index numbers

---

### 2. **Modification Time Tracking**

Each cached file now stores:
```json
{
  "name": "bass_synthetic_033.wav",
  "path": "/app/inst_test/.../bass_synthetic_033.wav",
  "mtime": 1706654321.123,  // ← File modification timestamp
  "audio": "bass_synthetic_033.wav",
  "tags": [...],
  ...
}
```

**What it tracks**:
- Last modification time of source file
- Used to detect when files are edited/updated

---

### 3. **Smart Cache Invalidation**

The system now checks **three conditions** before invalidating cache:

#### ✅ **Condition 1: SOUND_DIR Changed**
```
Cached: /app/ESC-50/audio
Current: /app/nsynth/audio
→ Invalidate entire cache (different dataset)
```

#### ✅ **Condition 2: File Set Changed**
```
New files: 5 files added to selection
Removed files: 3 files removed from selection
→ Invalidate entire cache (need to rebuild embeddings/UMAP)
```

#### ✅ **Condition 3: Files Modified**
```
bass_synthetic_033.wav: mtime changed from 1706654321 to 1706654500
keyboard_acoustic.wav: mtime changed from 1706654322 to 1706654501
→ Invalidate entire cache (source files were edited)
```

#### ❌ **Cache Valid**
```
✓ Same SOUND_DIR
✓ Same file set (exact match)
✓ All files have matching mtime
→ Load cached embeddings (fast!)
```

---

## Behavior Examples

### Example 1: Unchanged Files (Cache Hit)
```bash
# First run
Found 200 audio files
Using random sampling (shuffling files)
Selected 200 files for processing
Rebuilding cache
Loading OpenL3 model
[processes all 200 files - takes 5 minutes]

# Second run (no changes)
Found 200 audio files
Using random sampling (shuffling files)
Selected 200 files for processing
Cache is valid - all files unchanged
Loading cache (no model load)
[instant! <1 second]
```

### Example 2: Sequential Sampling (Deterministic)
```bash
# With RANDOM_SAMPLE = 0
Found 10000 audio files
Using sequential sampling (first 200 files)
Selected 200 files for processing
Cache is valid - all files unchanged
Loading cache (no model load)
```
✅ **Sequential mode always picks same files → cache persists**

### Example 3: Random Sampling (Explores Dataset)
```bash
# With RANDOM_SAMPLE = 1
Found 10000 audio files
Using random sampling (shuffling files)
Selected 200 files for processing
File selection changed (random sampling): 150 new, 150 removed
Invalidating cache - will rebuild with new file set
```
✅ **Random mode picks different files → cache invalidates (expected)**

### Example 4: File Modified
```bash
# User edits bass_synthetic_033.wav in external editor
Found 200 audio files
Selected 200 files for processing
1 file(s) modified since cache was created
Invalidating cache - will rebuild with updated files
```
✅ **Modified file detected → cache invalidates (correct!)**

### Example 5: Directory Changed
```bash
# User updates .env to point to different dataset
Found 300 audio files
SOUND_DIR changed from /app/ESC-50/audio to /app/nsynth/audio
Invalidating cache due to SOUND_DIR change
Cleared audio cache directory
Rebuilding cache
```
✅ **Different dataset → cache invalidates (correct!)**

---

## Cache Metadata Structure

**Updated meta.json entry**:
```json
{
  "name": "bass_synthetic_033-060-100.wav",
  "path": "/app/inst_test/nsynth-test.jsonwav/nsynth-test/audio/bass_synthetic_033-060-100.wav",
  "mtime": 1706654321.123456,
  "spec": "base64_encoded_spectrogram...",
  "audio": "bass_synthetic_033-060-100.wav",
  "tags": ["bass", "synthetic", "bright", "tonal"],
  "filename_tags": ["bass", "synthetic"],
  "spectral_tags": ["bright", "tonal", "percussive"],
  "spectral_features": {
    "brightness": 0.72,
    "warmth": 0.15,
    ...
  },
  "music_tags": {
    "voice_instrumental": "instrumental",
    ...
  }
}
```

**Key fields for cache validation**:
- `path` - Full path to source file
- `mtime` - Modification timestamp
- `audio` - Cached audio filename (now matches source)

---

## Backward Compatibility

**Old caches without mtime**:
```python
# Automatically backfills mtime on first load
if 'mtime' not in m and 'path' in m and os.path.exists(m['path']):
    m['mtime'] = os.path.getmtime(m['path'])
```

**Old caches with generic audio names**:
- Still supported (audio_0.wav, audio_1.wav, etc.)
- Next rebuild will use new naming scheme

---

## Performance Impact

**Cache Hit** (no changes):
- Load time: <1 second
- No GPU/model loading needed
- Instant results

**Cache Miss** (files changed):
- Full rebuild required
- Load OpenL3 model
- Process all files
- Time: ~1-2 seconds per file

**Recommendation**:
- Use `RANDOM_SAMPLE = 0` for development/testing (cache persists)
- Use `RANDOM_SAMPLE = 1` for exploration (fresh subset each run)

---

## Future Enhancements (Not Implemented Yet)

### Partial Cache Update
Instead of full rebuild when files change:
```python
# Pseudo-code for future implementation
if modified_files:
    log(f"Partial cache update: {len(modified_files)} files")
    for filepath in modified_files:
        # Reprocess just this file
        # Update embeddings[idx] in place
        # Re-run UMAP on updated embeddings
        # Re-run clustering
```

**Challenges**:
- UMAP is non-deterministic (global structure changes)
- Clustering changes with new embeddings
- Group names/IDs shift
- Need stable point IDs for UI consistency

**Current approach**: Full rebuild is simpler and safer

---

## Logging Output

### Successful Cache Load
```
[SoundSort] Found 200 audio files
[SoundSort] Using sequential sampling (first 200 files)
[SoundSort] Selected 200 files for processing
[SoundSort] Cache is valid - all files unchanged
[SoundSort] Loading cache (no model load)
```

### Cache Invalidation (File Change)
```
[SoundSort] Found 200 audio files
[SoundSort] Selected 200 files for processing
[SoundSort] 3 file(s) modified since cache was created
[SoundSort] Invalidating cache - will rebuild with updated files
[SoundSort] Cleared audio cache directory
[SoundSort] Rebuilding cache
```

### Cache Invalidation (New Files)
```
[SoundSort] Found 250 audio files
[SoundSort] File set changed: 50 added, 0 removed
[SoundSort] Invalidating cache - will rebuild with new file set
```

### Cache Invalidation (Random Sampling)
```
[SoundSort] Found 10000 audio files
[SoundSort] Using random sampling (shuffling files)
[SoundSort] File selection changed (random sampling): 150 new, 150 removed
[SoundSort] Invalidating cache due to random file selection change
```

---

## Configuration Tips

### Development/Testing
```python
MAX_FILES = 50
RANDOM_SAMPLE = 0  # Sequential - cache persists
```
- Fast iteration
- Consistent results
- Cache survives restarts

### Production/Exploration
```python
MAX_FILES = 500
RANDOM_SAMPLE = 1  # Random - explores dataset
```
- See different subsets
- Discover variety
- Fresh perspective each run

### Full Dataset Analysis
```python
MAX_FILES = 10000  # Or set to total file count
RANDOM_SAMPLE = 0   # Sequential - process all files once
```
- Complete dataset coverage
- Expensive first run
- Cache persists for subsequent runs

---

## Summary

✅ **Preserves original filenames** in audio_cache for easy tracking
✅ **Tracks file modification times** to detect changes
✅ **Smart invalidation** - only rebuilds when necessary
✅ **Clear logging** - explains why cache was invalidated
✅ **Backward compatible** - handles old cache format
✅ **Fast cache hits** - loads in <1 second when valid

The system now intelligently manages the cache, saving you time while ensuring accuracy when files change!
