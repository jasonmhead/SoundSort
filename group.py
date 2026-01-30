#!/usr/bin/env python3
"""
SoundSort
- Uses OpenL3 for audio embeddings (TensorFlow GPU)
- Interactive hover with audio preview
- Click to reveal side panel with detailed info
- Separated data/presentation for faster loading
- Enhanced metadata display
"""

# ===================== CONFIG ===================== #

MAX_FILES = 200

# File Sampling Strategy
# 0 = Sequential (deterministic, takes first MAX_FILES files found)
# 1 = Random (shuffles files before taking MAX_FILES)
RANDOM_SAMPLE = 1

SAMPLE_SECONDS = 2.0
SAMPLE_RATE = 48000

# OpenL3 Configuration
OPENL3_INPUT_REPR = "mel256"  # mel128, mel256, or linear
OPENL3_CONTENT_TYPE = "music"  # music or env (environmental sounds)
OPENL3_EMBEDDING_SIZE = 6144  # 512 or 6144

# Essentia Configuration (for musical tags)
USE_ESSENTIA = True  # Set to False to disable
ESSENTIA_INSTRUMENT_THRESHOLD = 0.3  # Confidence threshold for instruments

N_CLUSTERS = 16

# NOTE: Processing flags are now in .env file:
# - JUST_LOAD_UI: Skip all processing, just generate UI from cache
# - SKIP_AUDIO_IF_CACHED: Skip audio if cache exists, recalculate UMAP/clusters  
# - FORCE_REBUILD: Force complete rebuild
# - DEFER_SPECTROGRAMS, SKIP_PITCH_DETECTION, SKIP_PEAK_ANALYSIS: Performance flags
# - NUM_WORKERS, USE_PARALLEL: Parallel processing settings

CACHE_DIR = "cache"

EMB_FILE = "cache/embeddings.npy"
META_FILE = "cache/meta.json"
UMAP_FILE = "cache/umap.npy"
CLUSTER_FILE = "cache/clusters.npy"

DATA_OUT = "soundsort_data.json"
AUDIO_DIR = "audio_cache"

# ===================== AUDIO CHARACTERISTIC THRESHOLDS ===================== #
# These values control when spectral tags are applied to audio files.
#
# IMPORTANT: All thresholds are PERCENTILE-BASED (0.0 to 1.0 = 0th to 100th percentile)
# Tags are generated AFTER dataset-wide normalization, so thresholds are relative
# to the specific audio collection being analyzed.
#
# Example: BRIGHTNESS_DARK_THRESHOLD = 0.30 means "below 30th percentile = dark"
#          This adapts automatically whether you're analyzing music, SFX, or voice!
#
# Adjust these to control tag sensitivity. Lower values = more sounds get the tag.

# Frequency Band Definitions (Hz ranges)
# Customize these to match your audio analysis needs (e.g., music production, sound design, etc.)
FREQ_BAND_SUB_BASS_MIN = 20         # Sub-bass lower bound (Hz)
FREQ_BAND_SUB_BASS_MAX = 60         # Sub-bass upper bound (Hz)
FREQ_BAND_BASS_MIN = 60             # Bass lower bound (Hz)
FREQ_BAND_BASS_MAX = 250            # Bass upper bound (Hz)
FREQ_BAND_LOW_MID_MIN = 250         # Low-mid lower bound (Hz)
FREQ_BAND_LOW_MID_MAX = 500         # Low-mid upper bound (Hz)
FREQ_BAND_MID_MIN = 500             # Mid lower bound (Hz)
FREQ_BAND_MID_MAX = 2000            # Mid upper bound (Hz)
FREQ_BAND_HIGH_MID_MIN = 2000       # High-mid lower bound (Hz)
FREQ_BAND_HIGH_MID_MAX = 4000       # High-mid upper bound (Hz)
FREQ_BAND_HIGH_MIN = 4000           # High lower bound (Hz)
FREQ_BAND_HIGH_MAX = 8000           # High upper bound (Hz)
FREQ_BAND_VERY_HIGH_MIN = 8000      # Very high lower bound (Hz)
FREQ_BAND_VERY_HIGH_MAX = 20000     # Very high upper bound (Hz)

# Frequency Band Energy Thresholds (PERCENTILE: 0.0-1.0 where 1.0 = 100th percentile)
FREQ_SUB_BASS_THRESHOLD = 0.60      # Above 60th percentile = sub_bass tag
FREQ_BASS_HEAVY_THRESHOLD = 0.60    # Above 60th percentile = bass_heavy tag
FREQ_MID_FOCUSED_THRESHOLD = 0.60   # Above 60th percentile = mid_focused tag
FREQ_BRIGHT_HIGH_THRESHOLD = 0.60   # Above 60th percentile = bright_high tag
FREQ_BRIGHT_VERY_HIGH_THRESHOLD = 0.60  # Above 60th percentile = very_high tag

# Brightness Thresholds (PERCENTILE: 0.0-1.0 relative to dataset)
BRIGHTNESS_DARK_THRESHOLD = 0.35    # Below 35th percentile = "dark"
BRIGHTNESS_AIRY_THRESHOLD = 0.70    # Above 70th percentile = "airy"

# Texture Thresholds (PERCENTILE: 0.0-1.0 relative to dataset)
TEXTURE_TONAL_THRESHOLD = 0.30      # Below 30th percentile flatness = "tonal"
TEXTURE_NOISY_THRESHOLD = 0.70      # Above 70th percentile flatness = "noisy"
TEXTURE_TEXTURED_MIN = 0.40         # Flatness 40-60th percentile = "textured"
TEXTURE_TEXTURED_MAX = 0.60

TEXTURE_ROUGH_ZCR_THRESHOLD = 0.70  # Above 70th percentile ZCR = "rough"
TEXTURE_HARSH_BANDWIDTH_RATIO = 0.70 # Above 70th percentile bandwidth = "harsh"
TEXTURE_SMOOTH_BANDWIDTH_RATIO = 0.30 # Below 30th percentile bandwidth = "smooth"

# Temporal Thresholds (PERCENTILE: 0.0-1.0 relative to dataset)
TEMPORAL_PERCUSSIVE_ONSET_THRESHOLD = 0.70   # Above 70th percentile = "percussive"
TEMPORAL_SUSTAINED_ONSET_THRESHOLD = 0.30    # Below 30th percentile = "sustained"
TEMPORAL_STEADY_RMS_STD_RATIO = 0.30         # Below 30th percentile variability = "steady"
TEMPORAL_DYNAMIC_RMS_STD_RATIO = 0.70        # Above 70th percentile variability = "dynamic"
TEMPORAL_DECAY_RATIO = 0.70                  # Decay pattern detected = "decaying"
TEMPORAL_GROWTH_RATIO = 0.70                 # Growth pattern detected = "growing"

# Voice Detection Thresholds (for Essentia music analysis - ABSOLUTE Hz values)
VOICE_CENTROID_MIN = 1000           # Minimum spectral centroid (Hz)
VOICE_CENTROID_MAX = 4000           # Maximum spectral centroid (Hz)
VOICE_BANDWIDTH_MAX = 2000          # Maximum spectral bandwidth
VOICE_ZCR_MIN = 0.05                # Minimum zero-crossing rate
VOICE_ZCR_MAX = 0.15                # Maximum zero-crossing rate
VOICE_SCORE_THRESHOLD = 0.5         # Score above this = "voice", below = "instrumental"

# Instrument Detection Thresholds (for Essentia music analysis - ABSOLUTE Hz values)
INSTRUMENT_HIGH_PITCHED_CENTROID = 3000     # Spectral centroid above this = "high_pitched"
INSTRUMENT_PERCUSSIVE_ZCR = 0.1             # Zero-crossing rate above this = "percussive"
INSTRUMENT_BASS_ROLLOFF = 2000              # Spectral rolloff below this = "bass"

# Harmonics Analysis Thresholds (PERCENTILE: 0.0-1.0 relative to dataset)
HARMONICS_HARMONIC_RATIO_THRESHOLD = 0.60   # Above 60th percentile = "harmonic"
HARMONICS_PERCUSSIVE_RATIO_THRESHOLD = 0.60 # Above 60th percentile = "percussive_sound"
HARMONICS_PITCH_CONFIDENCE_THRESHOLD = 0.50 # Above 50th percentile = "pitched"
HARMONICS_PITCH_STABILITY_THRESHOLD = 0.70  # Above 70th percentile = "stable_pitch"
HARMONICS_HARMONICITY_THRESHOLD = 0.60      # Above 60th percentile = "highly_harmonic"
HARMONICS_INHARMONICITY_THRESHOLD = 0.60    # Above 60th percentile = "inharmonic"

# ================================================ #

# ================================================ #

import os
import json
import random
import base64
import io
import re
import time
import signal
from multiprocessing import Pool, cpu_count, Manager, TimeoutError as MPTimeoutError
from functools import partial
from contextlib import contextmanager

# Configure TensorFlow environment BEFORE importing
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings (0=all, 1=info, 2=warning, 3=error)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Disable GPU to avoid CUDA errors in Docker

import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv

import librosa
import soundfile as sf
import tensorflow as tf

import umap
from sklearn.cluster import KMeans

import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex

# Using OpenL3 for audio embeddings
import openl3

# Additional TensorFlow configuration
tf.get_logger().setLevel('ERROR')  # Only show errors

# ===================== UTILS ===================== #

def log(msg):
    print(f"[SoundSort] {msg}")


# Optional: Essentia for music analysis tags
ESSENTIA_AVAILABLE = False
if USE_ESSENTIA:
    try:
        import essentia.standard as es
        ESSENTIA_AVAILABLE = True
        log("Essentia loaded - music tags enabled")
    except ImportError:
        log("Essentia not available - install with: pip install essentia-tensorflow")
        log("Running without music tags")


def ensure_dirs():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(AUDIO_DIR, exist_ok=True)


def clear_audio_cache():
    """Clear all files in audio_cache directory"""
    if os.path.exists(AUDIO_DIR):
        import shutil
        for filename in os.listdir(AUDIO_DIR):
            filepath = os.path.join(AUDIO_DIR, filename)
            try:
                if os.path.isfile(filepath):
                    os.unlink(filepath)
            except Exception as e:
                log(f"Failed to delete {filepath}: {e}")
        log(f"Cleared audio cache directory")


def cache_valid():

    files = [EMB_FILE, META_FILE, UMAP_FILE, CLUSTER_FILE]

    if not all(os.path.exists(f) for f in files):
        return False

    try:
        emb = np.load(EMB_FILE)
        clu = np.load(CLUSTER_FILE)

        with open(META_FILE) as f:
            meta = json.load(f)

        if not (len(emb) == len(meta) == len(clu)):
            return False

        for m in meta:
            for k in ["audio", "spec", "name", "tags"]:
                if k not in m:
                    return False
            
            # Check if cache has new fields from recent update
            # If spectral_features exist, they must have raw_values for new tag system
            if 'spectral_features' in m:
                sf = m['spectral_features']
                if 'raw_values' not in sf:
                    log("Cache invalid: missing 'raw_values' in spectral_features (old cache format)")
                    return False
        
        # Check if SOUND_DIR changed by comparing first file path
        # If the cached path is from a different directory, invalidate cache
        if meta and 'path' in meta[0]:
            cached_path = meta[0]['path']
            # Extract the base directory from cached path
            # If it doesn't match current SOUND_DIR, cache is invalid
            # We'll do this check in main() after SOUND_DIR is loaded
            pass

        return True

    except Exception as e:
        log(f"Cache invalid: {e}")
        return False


# ===================== AUDIO ===================== #

def load_audio_safe(path, sr, max_sec):

    try:
        y, _ = librosa.load(path, sr=sr, mono=True)

        y = np.asarray(y, dtype=np.float32).flatten()

        max_len = int(sr * max_sec)

        return y[:max_len]

    except:
        return None


def audio_to_base64(y, sr):

    buf = io.BytesIO()

    sf.write(buf, y, sr, format="WAV")

    buf.seek(0)

    return base64.b64encode(buf.read()).decode()


# ===================== TAG EXTRACTION ===================== #

def extract_filename_tags(path):
    """
    Extract semantic tags from filename only (not path).
    Handles various naming patterns like:
    - bass-acoustic-forte-C2.wav → [bass, acoustic, forte]
    - bass_synthetic_033-060-100.wav → [bass, synthetic]
    - dog_bark_23.wav → [dog, bark]
    
    Filters out numeric-only segments and common noise words.
    """
    name = os.path.basename(path).lower()
    
    # Remove file extension
    name = os.path.splitext(name)[0]
    
    text = name  # Only use filename, not folder path
    
    # Split on common delimiters: -, _, space, etc.
    parts = re.split(r"[-_\s.]+", text)
    
    # Expanded ignore set to reduce noisy filename tokens
    ignore = {
        "wav","mp3","flac","aiff","ogg","m4a",
        "the","and","of","to","in","a","an",
        # common folders / user/file artifacts
        "home","documents","desktop","downloads","users","user",
        "master","grouping","tools","audio","data","esc","esc50","jason",
        "test","train","val","validation",
        # common numeric patterns
        "v1","v2","v3","final","mix","master"
    }
    
    tags = set()
    
    for p in parts:
        # Clean up token
        p = p.strip()
        
        if not p:
            continue
        if len(p) <= 2:
            continue
        if p in ignore:
            continue
            
        # Skip if purely numeric (but allow tokens with letters AND numbers)
        if p.isdigit():
            continue
            
        # Skip tokens that are mostly numbers (like "033" or "060")
        if sum(c.isdigit() for c in p) > len(p) * 0.7:
            continue
        
        # Skip common numeric patterns (note names with octaves, etc.)
        if re.match(r'^[a-g][#b]?\d+$', p):  # e.g., C2, F#4, Bb3
            continue
            
        tags.add(p)
    
    return sorted(tags)


def analyze_spectrogram_features(y, sr, skip_pitch=False, skip_peaks=False):
    """
    Extract rich audio characteristics from spectrogram analysis.
    
    Returns dict with:
        - brightness: high-frequency energy ratio
        - warmth: low-frequency energy ratio
        - noisiness: spectral flatness
        - harmonicity: pitch clarity
        - percussiveness: onset strength
        - texture_tags: descriptive tags (smooth, rough, grainy, etc.)
        - temporal_tags: envelope characteristics (sustained, decaying, etc.)
        - frequency_tags: frequency range tags (sub_bass, bass, mid, high, etc.)
    """
    try:
        import librosa
        
        result = {}
        
        # Compute STFT
        S = np.abs(librosa.stft(y))
        
        # Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        
        # RMS energy
        rms = librosa.feature.rms(y=y)[0]
        
        # Compute average values
        centroid_mean = float(np.mean(spectral_centroid))
        rolloff_mean = float(np.mean(spectral_rolloff))
        bandwidth_mean = float(np.mean(spectral_bandwidth))
        flatness_mean = float(np.mean(spectral_flatness))
        zcr_mean = float(np.mean(zcr))
        rms_mean = float(np.mean(rms))
        
        # Temporal features
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        onset_mean = float(np.mean(onset_env))
        
        # Energy envelope shape
        rms_max = float(np.max(rms))
        rms_std = float(np.std(rms))
        
        # Frequency band energy distribution
        freqs = librosa.fft_frequencies(sr=sr)
        
        # Define frequency bands (in Hz) - using configurable values from config section
        sub_bass = (FREQ_BAND_SUB_BASS_MIN, FREQ_BAND_SUB_BASS_MAX)
        bass = (FREQ_BAND_BASS_MIN, FREQ_BAND_BASS_MAX)
        low_mid = (FREQ_BAND_LOW_MID_MIN, FREQ_BAND_LOW_MID_MAX)
        mid = (FREQ_BAND_MID_MIN, FREQ_BAND_MID_MAX)
        high_mid = (FREQ_BAND_HIGH_MID_MIN, FREQ_BAND_HIGH_MID_MAX)
        high = (FREQ_BAND_HIGH_MIN, FREQ_BAND_HIGH_MAX)
        very_high = (FREQ_BAND_VERY_HIGH_MIN, FREQ_BAND_VERY_HIGH_MAX)
        
        def band_energy(S, freqs, band):
            """Calculate energy in frequency band"""
            mask = (freqs >= band[0]) & (freqs < band[1])
            if not np.any(mask):
                return 0.0
            return float(np.mean(np.sum(S[mask, :], axis=0)))
        
        energies = {
            'sub_bass': band_energy(S, freqs, sub_bass),
            'bass': band_energy(S, freqs, bass),
            'low_mid': band_energy(S, freqs, low_mid),
            'mid': band_energy(S, freqs, mid),
            'high_mid': band_energy(S, freqs, high_mid),
            'high': band_energy(S, freqs, high),
            'very_high': band_energy(S, freqs, very_high)
        }
        
        total_energy = sum(energies.values())
        if total_energy > 0:
            for k in energies:
                energies[k] /= total_energy
        
        # Store numeric features
        result['brightness'] = float(centroid_mean / (sr / 2))  # Normalized to 0-1
        result['warmth'] = energies['bass'] + energies['low_mid']
        result['noisiness'] = flatness_mean
        result['percussiveness'] = onset_mean
        
        # Store raw values needed for tag generation later (after dataset normalization)
        result['raw_values'] = {
            'sub_bass_energy': energies['sub_bass'],
            'bass_energy': energies['bass'],
            'mid_energy': energies['mid'],
            'high_energy': energies['high'],
            'very_high_energy': energies['very_high'],
            'flatness': flatness_mean,
            'zcr': zcr_mean,
            'bandwidth': bandwidth_mean,
            'bandwidth_normalized': bandwidth_mean / sr,  # Normalize by sample rate
            'onset_strength': onset_mean,
            'rms_variability': rms_std / (rms_mean + 1e-6),
            'rms_first_half': float(np.mean(rms[:len(rms)//2])),
            'rms_second_half': float(np.mean(rms[len(rms)//2:])),
            'sr': sr  # Store sample rate for later use
        }
        
        # ===================== HARMONICS ANALYSIS ===================== #
        # Harmonic/Percussive Source Separation (HPSS)
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        
        # Calculate harmonic vs percussive energy ratio
        harmonic_energy = float(np.sum(y_harmonic ** 2))
        percussive_energy = float(np.sum(y_percussive ** 2))
        total_hpss_energy = harmonic_energy + percussive_energy
        
        if total_hpss_energy > 0:
            harmonic_ratio = harmonic_energy / total_hpss_energy
            percussive_ratio = percussive_energy / total_hpss_energy
        else:
            harmonic_ratio = 0.5
            percussive_ratio = 0.5
        
        result['harmonic_ratio'] = float(harmonic_ratio)
        result['percussive_ratio'] = float(percussive_ratio)
        
        # Pitch detection using YIN algorithm (good for monophonic sources)
        # This is VERY slow, so skip if performance flag is set
        if not skip_pitch:
            try:
                f0 = librosa.yin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)
                # Filter out unvoiced frames (f0 very close to fmin or fmax indicates uncertainty)
                valid_f0 = f0[(f0 > librosa.note_to_hz('C2') + 10) & (f0 < librosa.note_to_hz('C7') - 10)]
                
                if len(valid_f0) > 0:
                    f0_mean = float(np.mean(valid_f0))
                    f0_std = float(np.std(valid_f0))
                    f0_confidence = len(valid_f0) / len(f0)  # Fraction of frames with valid pitch
                    
                    result['pitch_hz'] = f0_mean
                    result['pitch_stability'] = float(1.0 / (1.0 + f0_std / (f0_mean + 1e-6)))  # 0-1, higher = more stable
                    result['pitch_confidence'] = float(f0_confidence)
                    
                    # Convert to note name
                    try:
                        note_name = librosa.hz_to_note(f0_mean)
                        result['pitch_note'] = note_name
                    except:
                        result['pitch_note'] = 'N/A'
                else:
                    result['pitch_hz'] = 0
                    result['pitch_stability'] = 0
                    result['pitch_confidence'] = 0
                    result['pitch_note'] = 'unpitched'
            except Exception as e:
                # If pitch detection fails, set defaults
                result['pitch_hz'] = 0
                result['pitch_stability'] = 0
                result['pitch_confidence'] = 0
                result['pitch_note'] = 'N/A'
        else:
            # Skip pitch detection for performance
            result['pitch_hz'] = 0
            result['pitch_stability'] = 0
            result['pitch_confidence'] = 0
            result['pitch_note'] = 'N/A'
        
        # Harmonic-to-Noise Ratio estimate (using harmonic energy vs residual)
        # Higher values = more tonal/harmonic content
        # This is different from noisiness (spectral flatness) - focuses on periodicity
        if total_hpss_energy > 0:
            hnr_db = 10 * np.log10((harmonic_energy + 1e-10) / (percussive_energy + 1e-10))
            # Normalize to 0-1 range (typical range: -20 to +20 dB)
            hnr_normalized = float(np.clip((hnr_db + 20) / 40, 0, 1))
        else:
            hnr_normalized = 0.5
        
        result['harmonicity'] = hnr_normalized
        
        # Inharmonicity measure (deviation from integer harmonic ratios)
        # Uses spectral peaks to estimate how much the partials deviate from perfect harmonics
        # This is SLOW (peak picking for every frame), so skip if performance flag is set
        if not skip_peaks:
            try:
                # Get spectral peaks
                S_db = librosa.amplitude_to_db(S, ref=np.max)
                peaks = []
                for frame in range(S_db.shape[1]):
                    frame_peaks = librosa.util.peak_pick(S_db[:, frame], pre_max=3, post_max=3, 
                                                          pre_avg=3, post_avg=5, delta=0.5, wait=10)
                    if len(frame_peaks) > 0:
                        peaks.append(freqs[frame_peaks])
                
                if len(peaks) > 0 and result['pitch_hz'] > 0:
                    # Calculate inharmonicity based on deviation from integer multiples of f0
                    all_peaks = np.concatenate(peaks)
                    f0 = result['pitch_hz']
                    
                    # Find closest harmonic for each peak
                    deviations = []
                    for peak_freq in all_peaks:
                        if peak_freq > f0:  # Only consider frequencies above fundamental
                            harmonic_num = np.round(peak_freq / f0)
                            expected_freq = harmonic_num * f0
                            deviation = abs(peak_freq - expected_freq) / expected_freq
                            deviations.append(deviation)
                    
                    if len(deviations) > 0:
                        inharmonicity = float(np.mean(deviations))
                        result['inharmonicity'] = min(inharmonicity, 1.0)  # Cap at 1.0
                    else:
                        result['inharmonicity'] = 0.5
                else:
                    result['inharmonicity'] = 0.5
            except:
                result['inharmonicity'] = 0.5
        else:
            # Skip expensive peak analysis for performance
            result['inharmonicity'] = 0.5
        
        # Tags will be generated later after dataset-wide normalization
        result['frequency_tags'] = []
        result['texture_tags'] = []
        result['temporal_tags'] = []
        result['harmonics_tags'] = []
        result['spectral_tags'] = []
        
        return result
        
    except Exception as e:
        log(f"Spectrogram analysis failed: {e}")
        return {
            'brightness': 0.5,
            'warmth': 0.5,
            'noisiness': 0.5,
            'percussiveness': 0.5,
            'harmonic_ratio': 0.5,
            'percussive_ratio': 0.5,
            'harmonicity': 0.5,
            'inharmonicity': 0.5,
            'pitch_hz': 0,
            'pitch_stability': 0,
            'pitch_confidence': 0,
            'pitch_note': 'N/A',
            'frequency_tags': [],
            'texture_tags': [],
            'temporal_tags': [],
            'harmonics_tags': [],
            'spectral_tags': []
        }


def extract_tags(path):
    """Legacy function for backward compatibility"""
    return extract_filename_tags(path)


# ===================== ESSENTIA MUSIC ANALYSIS ===================== #

def analyze_music_essentia(y, sr):
    """
    Extract musical tags using spectral features
    
    Returns dict with:
        - instruments: list of detected instruments (based on spectral features)
        - voice_instrumental: estimated based on spectral characteristics
    
    Note: This uses spectral features only. For better accuracy, download
    Essentia pre-trained models and update the code to use TensorFlow models.
    """
    if not ESSENTIA_AVAILABLE:
        return {}
    
    try:
        results = {}
        
        # Use spectral features for all analysis (no TensorFlow models needed)
        import librosa
        
        # Extract spectral features
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        spectral_bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        
        # Estimate voice vs instrumental based on spectral characteristics
        # Voice typically has: moderate centroid, lower bandwidth, less variation
        voice_score = 0.0
        if VOICE_CENTROID_MIN < spectral_centroid < VOICE_CENTROID_MAX:
            voice_score += 0.3
        if spectral_bandwidth < VOICE_BANDWIDTH_MAX:
            voice_score += 0.3
        if VOICE_ZCR_MIN < zcr < VOICE_ZCR_MAX:
            voice_score += 0.4
        
        results['voice_instrumental'] = 'voice' if voice_score > VOICE_SCORE_THRESHOLD else 'instrumental'
        results['voice_score'] = voice_score
        
        # Instrument detection using spectral features
        instruments = []
        if spectral_centroid > INSTRUMENT_HIGH_PITCHED_CENTROID:
            instruments.append({"label": "high_pitched", "score": 0.7})
        if zcr > INSTRUMENT_PERCUSSIVE_ZCR:
            instruments.append({"label": "percussive", "score": 0.6})
        if spectral_rolloff < INSTRUMENT_BASS_ROLLOFF:
            instruments.append({"label": "bass", "score": 0.5})
        
        results['instruments'] = instruments
        
        return results
        
    except Exception as e:
        log(f"Essentia analysis failed: {e}")
        return {}


# ===================== SPECTROGRAM ===================== #

def make_spectrogram(y, sr):

    plt.figure(figsize=(3,2))

    S = librosa.amplitude_to_db(
        np.abs(librosa.stft(y)),
        ref=np.max
    )

    librosa.display.specshow(S)

    plt.axis("off")

    buf = io.BytesIO()

    plt.savefig(
        buf,
        format="png",
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()

    buf.seek(0)

    return base64.b64encode(buf.read()).decode()


# ===================== PARALLEL PROCESSING ===================== #

def worker_init():
    """Initialize worker process - ignore keyboard interrupts in workers"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


class ProgressMonitor:
    """Monitor progress of parallel workers with timeout detection"""
    
    def __init__(self, total_tasks, check_interval=5, heartbeat_file=None):
        self.total_tasks = total_tasks
        self.check_interval = check_interval
        self.last_completed = 0
        self.last_check_time = time.time()
        self.stall_warnings = 0
        self.heartbeat_file = heartbeat_file or "cache/.heartbeat"
        
        # Create heartbeat file
        try:
            with open(self.heartbeat_file, 'w') as f:
                f.write(f"{time.time()}\n")
        except:
            pass
        
    def update(self, completed_count):
        """Update progress and check for stalls"""
        current_time = time.time()
        time_since_check = current_time - self.last_check_time
        
        # Update heartbeat
        try:
            with open(self.heartbeat_file, 'w') as f:
                f.write(f"{current_time}\n{completed_count}/{self.total_tasks}\n")
        except:
            pass
        
        if time_since_check >= self.check_interval:
            progress_made = completed_count - self.last_completed
            
            if progress_made == 0 and completed_count < self.total_tasks:
                self.stall_warnings += 1
                log(f"⚠️  Warning: No progress in {time_since_check:.1f}s "
                    f"({completed_count}/{self.total_tasks} completed, "
                    f"stall #{self.stall_warnings})")
                
                if self.stall_warnings >= 3:
                    log(f"❌ Workers appear to be stuck after {self.stall_warnings} stall warnings")
                    return False  # Signal to abort
            else:
                rate = progress_made / time_since_check if time_since_check > 0 else 0
                eta = (self.total_tasks - completed_count) / rate if rate > 0 else 0
                log(f"✓ Progress: {completed_count}/{self.total_tasks} "
                    f"({rate:.1f} files/sec, ETA: {eta:.0f}s)")
                self.stall_warnings = 0  # Reset on progress
            
            self.last_completed = completed_count
            self.last_check_time = current_time
        
        return True  # Continue processing
    
    def cleanup(self):
        """Remove heartbeat file"""
        try:
            if os.path.exists(self.heartbeat_file):
                os.remove(self.heartbeat_file)
        except:
            pass


def load_audio_worker_with_timeout(args):
    """
    Wrapper around load_audio_worker with timeout protection
    """
    filepath, sample_cfg, essentia_cfg, worker_id = args
    
    try:
        # Add start time for tracking
        start_time = time.time()
        
        # Call the actual worker
        result = load_audio_worker((filepath, sample_cfg, essentia_cfg))
        
        # Add timing info
        elapsed = time.time() - start_time
        result['worker_id'] = worker_id
        result['elapsed'] = elapsed
        
        return result
        
    except Exception as e:
        return {
            'success': False,
            'error': f'Worker exception for {filepath}: {str(e)}',
            'filepath': filepath,
            'worker_id': worker_id
        }


def load_audio_worker(args):
    """
    Worker function for parallel audio LOADING only (no TensorFlow).
    Loads audio file and extracts basic features/tags.
    OpenL3 embeddings will be computed serially later.
    
    Args:
        args: tuple of (file_path, sample_config, essentia_config)
    
    Returns:
        dict with keys: success, audio_data, filepath, features, error
    """
    filepath, sample_cfg, essentia_cfg = args
    
    try:
        # Load audio
        y = load_audio_safe(
            filepath,
            sample_cfg['sample_rate'],
            sample_cfg['sample_seconds']
        )
        
        if y is None:
            return {
                'success': False,
                'error': f'Failed to load audio: {filepath}',
                'filepath': filepath
            }
        
        # Generate spectrogram (expensive!) - skip if deferred
        if sample_cfg.get('defer_spectrograms', False):
            spec = None  # Will generate later if needed
        else:
            spec = make_spectrogram(y, sample_cfg['sample_rate'])
        
        # Get file modification time
        file_mtime = os.path.getmtime(filepath)
        
        # Extract filename-based tags
        filename_tags = extract_filename_tags(filepath)
        
        # Extract spectrogram-based features
        spectral_features = analyze_spectrogram_features(
            y, 
            sample_cfg['sample_rate'],
            skip_pitch=sample_cfg.get('skip_pitch_detection', False),
            skip_peaks=sample_cfg.get('skip_peak_analysis', False)
        )
        spectral_tags = spectral_features.get('spectral_tags', [])
        
        # Combine tags
        all_tags = sorted(set(filename_tags + spectral_tags))
        
        # Extract music tags with Essentia (if enabled)
        music_tags = {}
        if essentia_cfg['use_essentia'] and essentia_cfg['available']:
            music_tags = analyze_music_essentia(y, sample_cfg['sample_rate'])
        
        # Prepare audio filename
        original_name = os.path.basename(filepath)
        safe_name = re.sub(r'[^\w\-_\.]', '_', original_name)
        
        return {
            'success': True,
            'audio_data': y,
            'filepath': filepath,
            'audio_filename': safe_name,
            'spec': spec,
            'mtime': file_mtime,
            'tags': all_tags,
            'filename_tags': filename_tags,
            'spectral_tags': spectral_tags,
            'spectral_features': spectral_features,
            'music_tags': music_tags
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': f'Error loading {filepath}: {str(e)}',
            'filepath': filepath
        }


# ===================== MAIN ===================== #

def main():

    load_dotenv()

    # Load configuration from .env
    SOUND_DIR = os.getenv("SOUND_DIR")
    
    # Processing mode flags
    JUST_LOAD_UI = os.getenv("JUST_LOAD_UI", "false").lower() == "true"
    SKIP_AUDIO_IF_CACHED = os.getenv("SKIP_AUDIO_IF_CACHED", "false").lower() == "true"
    FORCE_REBUILD = os.getenv("FORCE_REBUILD", "false").lower() == "true"
    
    # Performance flags
    DEFER_SPECTROGRAMS = os.getenv("DEFER_SPECTROGRAMS", "true").lower() == "true"
    SKIP_PITCH_DETECTION = os.getenv("SKIP_PITCH_DETECTION", "false").lower() == "true"
    SKIP_PEAK_ANALYSIS = os.getenv("SKIP_PEAK_ANALYSIS", "false").lower() == "true"
    
    # Parallel processing
    NUM_WORKERS = int(os.getenv("NUM_WORKERS", "0"))
    USE_PARALLEL = os.getenv("USE_PARALLEL", "true").lower() == "true"
    WORKER_TIMEOUT = int(os.getenv("WORKER_TIMEOUT", "30"))
    PROGRESS_CHECK_INTERVAL = int(os.getenv("PROGRESS_CHECK_INTERVAL", "5"))

    if not SOUND_DIR:
        raise RuntimeError("SOUND_DIR missing from .env file")

    SOUND_DIR = os.path.expanduser(SOUND_DIR)
    
    # Log configuration
    log(f"Using SOUND_DIR: {SOUND_DIR}")
    log(f"Mode: JUST_LOAD_UI={JUST_LOAD_UI}, SKIP_AUDIO_IF_CACHED={SKIP_AUDIO_IF_CACHED}, FORCE_REBUILD={FORCE_REBUILD}")
    log(f"Performance: DEFER_SPECTROGRAMS={DEFER_SPECTROGRAMS}, SKIP_PITCH={SKIP_PITCH_DETECTION}, SKIP_PEAKS={SKIP_PEAK_ANALYSIS}")
    log(f"Parallel: USE_PARALLEL={USE_PARALLEL}, NUM_WORKERS={NUM_WORKERS if NUM_WORKERS > 0 else 'auto'}")
    
    # If JUST_LOAD_UI is set, skip everything and jump to UI generation
    if JUST_LOAD_UI:
        log("JUST_LOAD_UI mode: Loading cache and generating UI only")
        
        if not all(os.path.exists(f) for f in [EMB_FILE, META_FILE, UMAP_FILE, CLUSTER_FILE]):
            raise RuntimeError("JUST_LOAD_UI mode requires existing cache files. Run without this flag first.")
        
        # Load cached data
        embeddings = np.load(EMB_FILE)
        coords = np.load(UMAP_FILE)
        clusters = np.load(CLUSTER_FILE)
        with open(META_FILE) as f:
            meta = json.load(f)
        
        log(f"Loaded {len(embeddings)} embeddings, {len(coords)} coords, {len(clusters)} clusters, {len(meta)} meta items")
    
    # Normal processing flow - only run if NOT in JUST_LOAD_UI mode
    if not JUST_LOAD_UI:
        # Check that SOUND_DIR exists
        if not os.path.exists(SOUND_DIR):
            raise RuntimeError(f"SOUND_DIR does not exist: {SOUND_DIR}")

        ensure_dirs()
    
        # ---------- GPU ---------- #
    
        # Check if GPU is available for TensorFlow (OpenL3)
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                # Enable memory growth for GPU
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                log(f"GPU available: {len(gpus)} device(s)")
            except RuntimeError as e:
                log(f"GPU setup error: {e}")
        else:
            log("No GPU detected, using CPU")
    
        # ---------- FILES ---------- #
    
        log("Scanning audio")
    
        exts = (".wav",".mp3",".flac",".ogg",".aiff")
    
        files = []
    
        for r,_,n in os.walk(SOUND_DIR):
            for f in n:
                if f.lower().endswith(exts):
                    files.append(os.path.join(r,f))
    
        log(f"Found {len(files)} audio files")
        
        # Apply sampling strategy
        if RANDOM_SAMPLE:
            log(f"Using random sampling (shuffling files)")
            random.shuffle(files)
        else:
            log(f"Using sequential sampling (first {MAX_FILES} files)")
        
        files = files[:MAX_FILES]
    
        log(f"Selected {len(files)} files for processing")
    
        # ---------- LOAD / BUILD ---------- #
    
        # Check if we should skip audio processing and just re-cluster/regenerate UI
        skip_audio_processing = False
        if SKIP_AUDIO_IF_CACHED:
            # Check if audio_cache directory has files and cache files exist
            audio_cache_files = []
            if os.path.exists(AUDIO_DIR):
                audio_cache_files = [f for f in os.listdir(AUDIO_DIR) if f.endswith(('.wav', '.mp3'))]
            
            has_audio_cache = len(audio_cache_files) > 0
            has_embeddings = os.path.exists(EMB_FILE) and os.path.exists(META_FILE)
            
            if has_audio_cache and has_embeddings:
                log(f"SKIP_AUDIO_IF_CACHED=True: Found {len(audio_cache_files)} cached audio files")
                log("Skipping audio loading/embedding - will only re-cluster and regenerate UI")
                skip_audio_processing = True
            else:
                if not has_audio_cache:
                    log(f"SKIP_AUDIO_IF_CACHED=True but audio_cache is empty - will process audio")
                if not has_embeddings:
                    log(f"SKIP_AUDIO_IF_CACHED=True but embeddings not found - will process audio")
        
        # Check if cache is valid and if it's for the same SOUND_DIR
        cache_is_valid = cache_valid() and not FORCE_REBUILD
        
        if cache_is_valid:
            # Additional checks for cache validity
            try:
                with open(META_FILE) as f:
                    cached_meta = json.load(f)
                
                # Check 1: Verify cached data is from current SOUND_DIR
                if cached_meta and 'path' in cached_meta[0]:
                    cached_sound_dir = os.path.dirname(os.path.dirname(cached_meta[0]['path']))
                    # Normalize paths for comparison
                    cached_sound_dir_norm = os.path.normpath(cached_sound_dir)
                    current_sound_dir_norm = os.path.normpath(SOUND_DIR)
                    
                    if cached_sound_dir_norm != current_sound_dir_norm:
                        log(f"SOUND_DIR changed from {cached_sound_dir_norm} to {current_sound_dir_norm}")
                        log("Invalidating cache due to SOUND_DIR change")
                        cache_is_valid = False
                        # Clear audio cache since we're switching directories
                        clear_audio_cache()
                
                # Check 2: Verify file count matches (after limiting to MAX_FILES)
                if cache_is_valid:
                    cached_file_count = len(cached_meta)
                    current_file_count = len(files)
                    
                    if cached_file_count != current_file_count:
                        log(f"File count changed: cached={cached_file_count}, current={current_file_count}")
                        log("Invalidating cache due to file count change")
                        cache_is_valid = False
                        clear_audio_cache()
                
                # Check 3: Smart file-level validation
                # Only invalidate cache for specific files that changed, not entire cache
                # Track which files need reprocessing based on:
                # - File is new (not in cache)
                # - File was modified (mtime changed)
                # - File was removed from selection
                if cache_is_valid:
                    # Get set of cached file paths
                    cached_paths = {m['path'] for m in cached_meta if 'path' in m}
                    current_paths = set(files)
                    
                    # Files that are new (not in cache)
                    new_files = current_paths - cached_paths
                    
                    # Files that were removed from selection
                    removed_files = cached_paths - current_paths
                    
                    # Files that exist in both but might have been modified
                    common_files = cached_paths & current_paths
                    
                    # Build a dict of path -> cached_meta for quick lookup
                    cached_meta_by_path = {m['path']: m for m in cached_meta if 'path' in m}
                    
                    modified_files = []
                    for filepath in common_files:
                        if os.path.exists(filepath):
                            current_mtime = os.path.getmtime(filepath)
                            cached_mtime = cached_meta_by_path[filepath].get('mtime', 0)
                            
                            # If file was modified after cache was created
                            if current_mtime > cached_mtime:
                                modified_files.append(filepath)
                    
                    # Decide if we need to invalidate entire cache or can do partial update
                    if new_files or removed_files:
                        # File set changed - need full rebuild to maintain consistency
                        if RANDOM_SAMPLE:
                            log(f"File selection changed (random sampling): {len(new_files)} new, {len(removed_files)} removed")
                        else:
                            log(f"File set changed: {len(new_files)} added, {len(removed_files)} removed")
                        
                        log("Invalidating cache - will rebuild with new file set")
                        cache_is_valid = False
                        clear_audio_cache()
                    elif modified_files:
                        # Only some files modified - could do partial update
                        # For now, invalidate entire cache for simplicity
                        # Future: implement partial cache update
                        log(f"{len(modified_files)} file(s) modified since cache was created")
                        log("Invalidating cache - will rebuild with updated files")
                        cache_is_valid = False
                        clear_audio_cache()
                    else:
                        # All files match and are up-to-date
                        log("Cache is valid - all files unchanged")
                    
            except Exception as e:
                log(f"Error checking cache validity: {e}")
                cache_is_valid = False
    
        # Handle skip_audio_processing mode - load embeddings/meta but force UMAP/clustering recalculation
        if skip_audio_processing:
            log("Loading cached embeddings and metadata (skipping audio processing)")
            
            embeddings = np.load(EMB_FILE)
            with open(META_FILE) as f:
                meta = json.load(f)
            
            log(f"Loaded {len(embeddings)} embeddings from cache")
            
            # Skip cache validity checks and jump straight to UMAP/clustering
            # Set flag to recalculate UMAP and clusters
            recalculate_umap_clusters = True
        else:
            # Normal flow - check cache validity
            recalculate_umap_clusters = False
        
        if not skip_audio_processing and cache_is_valid:
    
            log("Loading cache (no model load)")
    
            embeddings = np.load(EMB_FILE)
            coords = np.load(UMAP_FILE)
            clusters = np.load(CLUSTER_FILE)
    
            with open(META_FILE) as f:
                meta = json.load(f)
    
            # Ensure audio files are real files in AUDIO_DIR. Older caches may have embedded base64.
            def _write_base64_audio(s, idx, name):
                # s can be a data URL or raw base64; return filename written
                if s.startswith("data:"):
                    # data:<mime>;base64,AAA...
                    try:
                        b64 = s.split(',',1)[1]
                    except Exception:
                        b64 = s
                else:
                    b64 = s
    
                try:
                    data = base64.b64decode(b64)
                except Exception:
                    return None
    
                fn = re.sub(r"[^0-9a-zA-Z_.-]", "_", name)
                fn = f"audio_converted_{idx}_{fn}.wav"
                path = os.path.join(AUDIO_DIR, fn)
    
                try:
                    with open(path, 'wb') as out:
                        out.write(data)
                    return fn
                except Exception as e:
                    log(f"Failed to write audio file {path}: {e}")
                    return None
    
            changed = False
            for i, m in enumerate(tqdm(meta, desc="Converting embedded audio", unit="items")):
                a = m.get('audio','')
                if not a:
                    continue
    
                # If audio looks like a filename already, skip
                if isinstance(a, str) and (a.lower().endswith('.wav') or a.lower().endswith('.mp3')):
                    # File may exist or be missing; that's fine
                    continue
    
                # If it's long (likely base64) or contains 'data:' then write it out
                if isinstance(a, str) and (a.startswith('data:') or len(a) > 200):
                    fn = _write_base64_audio(a, i, m.get('name','audio'))
                    if fn:
                        meta[i]['audio'] = fn
                        changed = True
    
            if changed:
                    with open(META_FILE, 'w') as f:
                        json.dump(meta, f, indent=2)
                    log('Updated META_FILE with converted audio filenames')
    
            # If CLAP tags are missing in the cached meta, we skip them for OpenL3
            # OpenL3 doesn't provide zero-shot classification like CLAP
            # We'll rely on filename tags and neighbor-based tags instead
            for m in meta:
                if 'clap_tags' not in m:
                    m['clap_tags'] = []
                # Ensure music_tags exists (backfill for old cache)
                if 'music_tags' not in m:
                    m['music_tags'] = {}
                # Ensure new spectral fields exist
                if 'spectral_features' not in m:
                    m['spectral_features'] = {}
                if 'spectral_tags' not in m:
                    m['spectral_tags'] = []
                if 'filename_tags' not in m:
                    # Split existing tags into filename tags for backward compatibility
                    m['filename_tags'] = m.get('tags', [])
                # Backfill mtime if missing (for old caches)
                if 'mtime' not in m and 'path' in m and os.path.exists(m['path']):
                    m['mtime'] = os.path.getmtime(m['path'])
                    
            # Check if we need to regenerate spectral features for cached data
            def has_spectral_features(m):
                return ('spectral_features' in m and 
                        m['spectral_features'] and 
                        'brightness' in m['spectral_features'])
            
            need_spectral_features = any(not has_spectral_features(m) for m in meta)
            
            if need_spectral_features:
                log("Computing spectral features for cached data...")
                cache_updated = False
                for i, m in enumerate(tqdm(meta, desc="Analyzing spectrograms", unit="files")):
                    if has_spectral_features(m):
                        continue  # Skip if already has complete spectral features
                    
                    # Load the audio file
                    audio_path = m.get('path')
                    if audio_path and os.path.exists(audio_path):
                        try:
                            y = load_audio_safe(audio_path, SAMPLE_RATE, SAMPLE_SECONDS)
                            if y is not None:
                                # Extract spectral features
                                spectral_features = analyze_spectrogram_features(
                                    y, SAMPLE_RATE,
                                    skip_pitch=SKIP_PITCH_DETECTION,
                                    skip_peaks=SKIP_PEAK_ANALYSIS
                                )
                                m['spectral_features'] = spectral_features
                                m['spectral_tags'] = spectral_features.get('spectral_tags', [])
                                
                                # Extract filename tags if not present
                                if not m.get('filename_tags'):
                                    m['filename_tags'] = extract_filename_tags(audio_path)
                                
                                # Update combined tags
                                m['tags'] = sorted(set(m['filename_tags'] + m['spectral_tags']))
                                cache_updated = True
                        except Exception as e:
                            log(f"Failed to analyze {audio_path}: {e}")
                            m['spectral_features'] = {}
                            m['spectral_tags'] = []
                
                if cache_updated:
                    # Save updated cache
                    with open(META_FILE, 'w') as f:
                        json.dump(meta, f, indent=2)
                    log('Updated cache with spectral features')
                    
                    # Delete old soundsort_data.json to force regeneration
                    if os.path.exists('soundsort_data.json'):
                        os.remove('soundsort_data.json')
                        log('Deleted old soundsort_data.json - will regenerate with new spectral features')
                    
            # If music tags are missing/incomplete and Essentia is enabled, compute them now
            if USE_ESSENTIA and ESSENTIA_AVAILABLE:
                # Check if any file is missing music_tags or has incomplete tags
                # Complete tags should have 'voice_instrumental' field
                def has_complete_music_tags(m):
                    return ('music_tags' in m and 
                            m['music_tags'] and 
                            'voice_instrumental' in m['music_tags'])
                
                need_music_tags = any(not has_complete_music_tags(m) for m in meta)
                
                if need_music_tags:
                    log("Computing/updating music tags for cached data...")
                    for i, m in enumerate(tqdm(meta, desc="Analyzing music", unit="files")):
                        if has_complete_music_tags(m):
                            continue  # Skip if already has complete music tags
                        
                        # Load the audio file
                        audio_path = m.get('path')
                        if audio_path and os.path.exists(audio_path):
                            try:
                                y = load_audio_safe(audio_path, SAMPLE_RATE, SAMPLE_SECONDS)
                                if y is not None:
                                    m['music_tags'] = analyze_music_essentia(y, SAMPLE_RATE)
                            except Exception as e:
                                log(f"Failed to analyze {audio_path}: {e}")
                                m['music_tags'] = {}
                    
                    # Save updated cache
                    with open(META_FILE, 'w') as f:
                        json.dump(meta, f, indent=2)
                    log('Updated cache with music tags')
                    
                    # Delete old soundsort_data.json to force regeneration
                    if os.path.exists('soundsort_data.json'):
                        os.remove('soundsort_data.json')
                        log('Deleted old soundsort_data.json - will regenerate with new music tags')
        
        # If not skipping audio and cache is invalid, rebuild everything
        if not skip_audio_processing and not cache_is_valid:
    
            log("Rebuilding cache")
            
            # Clear audio cache directory before rebuilding
            clear_audio_cache()
    
            embeddings = []
            meta = []
    
            processed = 0
            failed = 0
            
            # Hybrid approach: Parallel audio loading, serial OpenL3 processing
            # This avoids TensorFlow multiprocessing issues while still benefiting from parallelism
            if USE_PARALLEL:
                num_workers = NUM_WORKERS if NUM_WORKERS > 0 else cpu_count()
                log(f"Using hybrid processing: parallel audio loading ({num_workers} workers), serial OpenL3")
                
                # Prepare configuration for workers (no OpenL3 config needed)
                sample_cfg = {
                    'sample_rate': SAMPLE_RATE,
                    'sample_seconds': SAMPLE_SECONDS,
                    'defer_spectrograms': DEFER_SPECTROGRAMS,
                    'skip_pitch_detection': SKIP_PITCH_DETECTION,
                    'skip_peak_analysis': SKIP_PEAK_ANALYSIS
                }
                
                essentia_cfg = {
                    'use_essentia': USE_ESSENTIA,
                    'available': ESSENTIA_AVAILABLE
                }
                
                # Prepare arguments for each file with worker IDs for tracking
                worker_args = [(f, sample_cfg, essentia_cfg, i) for i, f in enumerate(files)]
                
                # Step 1: Load and preprocess audio files in parallel with robust monitoring
                log(f"Step 1/2: Loading and preprocessing {len(files)} audio files in parallel...")
                log(f"Workers: {num_workers}, Timeout per file: {WORKER_TIMEOUT}s")
                
                # Create progress monitor
                progress_monitor = ProgressMonitor(len(files), PROGRESS_CHECK_INTERVAL)
                
                audio_results = []
                completed_count = 0
                
                try:
                    with Pool(processes=num_workers, initializer=worker_init) as pool:
                        # Use imap_unordered for true parallel processing
                        chunksize = max(1, len(files) // (num_workers * 4))
                        
                        log(f"Starting parallel processing with chunksize={chunksize}")
                        
                        # Use async map with timeout monitoring
                        result_iterator = pool.imap_unordered(
                            load_audio_worker_with_timeout, 
                            worker_args, 
                            chunksize=chunksize
                        )
                        
                        # Process results with progress monitoring
                        with tqdm(total=len(files), desc="Loading audio files", unit="files") as pbar:
                            for result in result_iterator:
                                audio_results.append(result)
                                completed_count += 1
                                pbar.update(1)
                                
                                # Check for stalls every N files
                                if completed_count % max(1, num_workers) == 0:
                                    if not progress_monitor.update(completed_count):
                                        log("Aborting due to worker stall")
                                        pool.terminate()
                                        pool.join()
                                        break
                                
                                # Log slow files
                                if result.get('elapsed', 0) > WORKER_TIMEOUT * 0.8:
                                    log(f"⚠️  Slow file (>{WORKER_TIMEOUT*0.8:.1f}s): {result.get('filepath', 'unknown')}")
                        
                        # Final progress update
                        progress_monitor.update(completed_count)
                        progress_monitor.cleanup()
                        
                except KeyboardInterrupt:
                    log("Interrupted by user, terminating workers...")
                    progress_monitor.cleanup()
                    pool.terminate()
                    pool.join()
                    raise
                except Exception as e:
                    log(f"Error in parallel processing: {e}")
                    progress_monitor.cleanup()
                    raise
                finally:
                    # Ensure heartbeat is cleaned up
                    try:
                        progress_monitor.cleanup()
                    except:
                        pass
                
                log(f"Parallel loading complete: {completed_count}/{len(files)} files processed")
                
                # Filter successful loads
                loaded_audio = [r for r in audio_results if r['success']]
                failed_loads = [r for r in audio_results if not r['success']]
                
                if failed_loads:
                    log(f"Failed files ({len(failed_loads)}):")
                    for fail in failed_loads[:10]:  # Show first 10 failures
                        log(f"  - {fail.get('error', 'Unknown error')}")
                    if len(failed_loads) > 10:
                        log(f"  ... and {len(failed_loads) - 10} more failures")
                    failed += len(failed_loads)
                
                # Calculate timing statistics
                if loaded_audio:
                    elapsed_times = [r.get('elapsed', 0) for r in loaded_audio]
                    avg_time = sum(elapsed_times) / len(elapsed_times)
                    max_time = max(elapsed_times)
                    log(f"Timing: avg={avg_time:.2f}s, max={max_time:.2f}s per file")
                
                log(f"Successfully loaded {len(loaded_audio)}/{len(files)} files")
                
                # Step 2: Process with OpenL3 serially (single model instance)
                if len(loaded_audio) > 0:
                    log(f"Step 2/2: Computing OpenL3 embeddings (serial, TensorFlow-safe)...")
                    log("Loading OpenL3 model once...")
                    openl3_model = openl3.models.load_audio_embedding_model(
                        input_repr=OPENL3_INPUT_REPR,
                        content_type=OPENL3_CONTENT_TYPE,
                        embedding_size=OPENL3_EMBEDDING_SIZE
                    )
                    
                    for result in tqdm(loaded_audio, desc="Computing embeddings", unit="files"):
                        try:
                            y = result['audio_data']
                            
                            # Get OpenL3 embeddings
                            emb, _ = openl3.get_audio_embedding(
                                y,
                                SAMPLE_RATE,
                                model=openl3_model,
                                input_repr=OPENL3_INPUT_REPR,
                                content_type=OPENL3_CONTENT_TYPE,
                                embedding_size=OPENL3_EMBEDDING_SIZE,
                                center=True,
                                hop_size=1.0
                            )
                            
                            # Take mean across frames
                            emb = np.mean(emb, axis=0)
                            
                            # Save audio to cache
                            audio_cache_path = os.path.join(AUDIO_DIR, result['audio_filename'])
                            sf.write(audio_cache_path, y, SAMPLE_RATE)
                            
                            # Generate spectrogram if it was deferred
                            spec = result['spec']
                            if spec is None and DEFER_SPECTROGRAMS:
                                spec = make_spectrogram(y, SAMPLE_RATE)
                            
                            # Store embedding and metadata
                            embeddings.append(emb)
                            meta.append({
                                'name': os.path.basename(result['filepath']),
                                'path': result['filepath'],
                                'mtime': result['mtime'],
                                'spec': result['spec'],
                                'audio': result['audio_filename'],
                                'tags': result['tags'],
                                'filename_tags': result['filename_tags'],
                                'spectral_tags': result['spectral_tags'],
                                'spectral_features': result['spectral_features'],
                                'music_tags': result['music_tags']
                            })
                            
                            processed += 1
                            
                        except Exception as e:
                            failed += 1
                            log(f"Error computing embedding for {result['filepath']}: {e}")
            
            else:
                # Serial processing (original code for debugging)
                log("Using serial processing (parallel disabled)")
                log("Loading OpenL3 model")
                openl3_model = openl3.models.load_audio_embedding_model(
                    input_repr=OPENL3_INPUT_REPR,
                    content_type=OPENL3_CONTENT_TYPE,
                    embedding_size=OPENL3_EMBEDDING_SIZE
                )
                
                for idx, f in enumerate(tqdm(files, desc="Processing audio (serial)", unit="files")):
    
                    y = load_audio_safe(
                        f,
                        SAMPLE_RATE,
                        SAMPLE_SECONDS
                    )
    
                    if y is None:
                        failed += 1
                        log(f"Failed to load: {f}")
                        continue
    
                    try:
                        # OpenL3 expects audio as (n_samples,) or (1, n_samples)
                        # Get embeddings using OpenL3
                        emb, _ = openl3.get_audio_embedding(
                            y, 
                            SAMPLE_RATE,
                            model=openl3_model,
                            input_repr=OPENL3_INPUT_REPR,
                            content_type=OPENL3_CONTENT_TYPE,
                            embedding_size=OPENL3_EMBEDDING_SIZE,
                            center=True,
                            hop_size=1.0
                        )
                        
                        # OpenL3 returns (n_frames, embedding_dim), take mean across frames
                        emb = np.mean(emb, axis=0)
    
                        spec = make_spectrogram(y, SAMPLE_RATE)
    
                        # Save audio with original filename to audio_cache
                        # Preserve original name for easy tracking
                        original_name = os.path.basename(f)
                        # Sanitize filename for filesystem safety
                        safe_name = re.sub(r'[^\w\-_\.]', '_', original_name)
                        audio_filename = safe_name
                        audio_cache_path = os.path.join(AUDIO_DIR, audio_filename)
                        sf.write(audio_cache_path, y, SAMPLE_RATE)
                        
                        # Get file modification time for change tracking
                        file_mtime = os.path.getmtime(f)
    
                        # Extract filename-based tags
                        filename_tags = extract_filename_tags(f)
    
                        # Extract spectrogram-based features and tags
                        spectral_features = analyze_spectrogram_features(
                            y, SAMPLE_RATE,
                            skip_pitch=SKIP_PITCH_DETECTION,
                            skip_peaks=SKIP_PEAK_ANALYSIS
                        )
                        spectral_tags = spectral_features.get('spectral_tags', [])
                        
                        # Combine filename tags and spectral tags
                        all_tags = sorted(set(filename_tags + spectral_tags))
    
                        # Extract music tags with Essentia
                        music_tags = {}
                        if USE_ESSENTIA and ESSENTIA_AVAILABLE:
                            music_tags = analyze_music_essentia(y, SAMPLE_RATE)
    
                        embeddings.append(emb)
    
                        meta.append({
                            "name": os.path.basename(f),
                            "path": f,
                            "mtime": file_mtime,  # Track modification time
                            "spec": spec,
                            "audio": audio_filename,  # Original filename preserved
                            "tags": all_tags,  # Combined filename + spectral tags
                            "filename_tags": filename_tags,  # Original filename tags
                            "spectral_tags": spectral_tags,  # Tags from audio analysis
                            "spectral_features": spectral_features,  # Full spectral feature dict
                            "music_tags": music_tags  # Essentia tags
                        })
                        
                        processed += 1
                        
                    except Exception as e:
                        failed += 1
                        log(f"Error processing {f}: {e}")
                        continue
    
            log(f"Successfully processed {processed} files, failed {failed} files")
            
            if len(embeddings) == 0:
                raise RuntimeError("No audio files were successfully processed. Check your SOUND_DIR and audio files.")
            
            embeddings = np.vstack(embeddings)
    
            # OpenL3 doesn't provide zero-shot classification like CLAP
            # We rely on filename tags and neighbor-based tags instead
            for m in meta:
                m['clap_tags'] = []  # Keep for backward compatibility with UI
    
        # Recalculate UMAP and clustering if needed (either rebuilt cache or skip_audio_processing mode)
        if recalculate_umap_clusters or (not skip_audio_processing and not cache_is_valid):
            log("UMAP (this may take a while)")
    
            reducer = umap.UMAP(
                metric="cosine",
                random_state=42,
                verbose=True
            )
    
            coords = reducer.fit_transform(embeddings)
    
            log("Clustering (KMeans)")
    
            kmeans = KMeans(
                n_clusters=N_CLUSTERS,
                n_init=20,
                random_state=42,
                verbose=1
            )
    
            clusters = kmeans.fit_predict(embeddings)
    
            log('Saving embeddings...')
            np.save(EMB_FILE, embeddings)
            log('Saved embeddings')
    
            log('Saving umap coords...')
            np.save(UMAP_FILE, coords)
            log('Saved umap coords')
    
            log('Saving clusters...')
            np.save(CLUSTER_FILE, clusters)
            log('Saved clusters')
    
            if not skip_audio_processing:
                # Only save meta if we rebuilt it (not in skip mode)
                log('Saving meta file...')
                with open(META_FILE,"w") as f:
                    json.dump(meta,f,indent=2)
                log('Saved meta file')
            
            # Delete old soundsort_data.json to force regeneration with new data
            if os.path.exists('soundsort_data.json'):
                os.remove('soundsort_data.json')
                log('Deleted old soundsort_data.json - will regenerate')
    

    # ---------- TAG SET ---------- #

    all_tags = sorted({
        t for m in meta for t in m["tags"]
    })

    # ---------- GROUP NAMES ---------- #

    group_names = {}
    for cluster_id in tqdm(range(N_CLUSTERS), desc="Naming groups", unit="groups"):
        # Find most common tags in this cluster
        cluster_indices = [i for i, c in enumerate(clusters) if c == cluster_id]
        cluster_tags = {}
        for idx in cluster_indices:
            for tag in meta[idx]["tags"]:
                cluster_tags[tag] = cluster_tags.get(tag, 0) + 1
        
        # Get top 2 tags
        if cluster_tags:
            top_tags = sorted(cluster_tags.items(), key=lambda x: x[1], reverse=True)[:2]
            group_names[cluster_id] = " ".join([t[0] for t in top_tags]).title()
        else:
            group_names[cluster_id] = f"Group {cluster_id + 1}"

    # ---------- PREPARE DATA ---------- #

    # Compute CLAP-derived info: normalize embeddings, cluster centroids,
    # predicted tags (from nearest neighbor filenames), and per-group positions/IDs.
    log("Preparing data")

    emb_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)

    # Build members dictionary and centroids for each cluster
    cluster_members = {i: np.where(clusters == i)[0].tolist() for i in range(N_CLUSTERS)}
    centroids = {}
    for cid, inds in cluster_members.items():
        if len(inds) > 0:
            cent = emb_norm[inds].mean(axis=0)
            centroids[cid] = cent / (np.linalg.norm(cent) + 1e-10)
        else:
            centroids[cid] = np.zeros((emb_norm.shape[1],), dtype=np.float32)

    TOP_K_NEIGHBORS = 10
    TOP_K_UI = 5  # how many neighbors to include in the UI
    TOP_N_TAGS = 3

    for i, m in enumerate(tqdm(meta, desc="Computing neighbors & ids", unit="items")):
        # similarities to all other examples (using normalized embeddings)
        sims = emb_norm @ emb_norm[i]
        # exclude self
        sims[i] = -1.0
        neighbor_idxs = np.argsort(-sims)[:TOP_K_NEIGHBORS]

        # Aggregate tags from nearest neighbors to form predicted tags
        tag_counts = {}
        for ni in neighbor_idxs:
            for t in meta[ni].get('tags', []):
                tag_counts[t] = tag_counts.get(t, 0) + 1

        predicted = [t for t,_ in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)][:TOP_N_TAGS]
        meta[i]['predicted_tags'] = predicted

        # Store top neighbors (for UI) with name and similarity score
        ui_neighbors = []
        for ni in neighbor_idxs[:TOP_K_UI]:
            ui_neighbors.append({
                "idx": int(ni),
                "name": meta[int(ni)]["name"],
                "score": float(sims[int(ni)])
            })
        meta[i]['neighbors'] = ui_neighbors

        # Determine position within the group by similarity to cluster centroid (1-based)
        cid = int(clusters[i])
        members = cluster_members.get(cid, [])
        if members:
            centroid = centroids[cid]
            member_sims = np.array([emb_norm[j] @ centroid for j in members])
            order = np.argsort(-member_sims)
            pos = int(np.where(np.array(members)[order] == i)[0][0]) + 1
        else:
            pos = 1

        meta[i]['group_position'] = pos
        meta[i]['id'] = f"{cid+1}-{pos}"

    # Center coordinates around origin for proper relative positioning
    coords_centered = coords - coords.mean(axis=0)
    xs = coords_centered[:,0].tolist()
    ys = coords_centered[:,1].tolist()

    # ===================== COMPUTE RELATIVE AUDIO CHARACTERISTICS ===================== #
    # Calculate dataset-wide statistics for relative/percentile-based filtering
    log("Computing relative audio characteristics...")
    
    # Extract all spectral feature values including harmonics
    brightness_values = []
    warmth_values = []
    noisiness_values = []
    percussiveness_values = []
    harmonic_ratio_values = []
    percussive_ratio_values = []
    harmonicity_values = []
    inharmonicity_values = []
    pitch_confidence_values = []
    pitch_stability_values = []
    
    # Extract raw values for frequency bands, texture, temporal
    sub_bass_energy_values = []
    bass_energy_values = []
    mid_energy_values = []
    high_energy_values = []
    very_high_energy_values = []
    flatness_values = []
    zcr_values = []
    bandwidth_values = []
    onset_strength_values = []
    rms_variability_values = []
    
    for m in meta:
        spec_feat = m.get("spectral_features", {})
        if spec_feat:
            # Main characteristics
            if 'brightness' in spec_feat:
                brightness_values.append(spec_feat['brightness'])
            if 'warmth' in spec_feat:
                warmth_values.append(spec_feat['warmth'])
            if 'noisiness' in spec_feat:
                noisiness_values.append(spec_feat['noisiness'])
            if 'percussiveness' in spec_feat:
                percussiveness_values.append(spec_feat['percussiveness'])
            
            # Harmonics
            if 'harmonic_ratio' in spec_feat:
                harmonic_ratio_values.append(spec_feat['harmonic_ratio'])
            if 'percussive_ratio' in spec_feat:
                percussive_ratio_values.append(spec_feat['percussive_ratio'])
            if 'harmonicity' in spec_feat:
                harmonicity_values.append(spec_feat['harmonicity'])
            if 'inharmonicity' in spec_feat:
                inharmonicity_values.append(spec_feat['inharmonicity'])
            if 'pitch_confidence' in spec_feat:
                pitch_confidence_values.append(spec_feat['pitch_confidence'])
            if 'pitch_stability' in spec_feat:
                pitch_stability_values.append(spec_feat['pitch_stability'])
            
            # Raw values for tag generation
            raw = spec_feat.get('raw_values', {})
            if raw:
                if 'sub_bass_energy' in raw:
                    sub_bass_energy_values.append(raw['sub_bass_energy'])
                if 'bass_energy' in raw:
                    bass_energy_values.append(raw['bass_energy'])
                if 'mid_energy' in raw:
                    mid_energy_values.append(raw['mid_energy'])
                if 'high_energy' in raw:
                    high_energy_values.append(raw['high_energy'])
                if 'very_high_energy' in raw:
                    very_high_energy_values.append(raw['very_high_energy'])
                if 'flatness' in raw:
                    flatness_values.append(raw['flatness'])
                if 'zcr' in raw:
                    zcr_values.append(raw['zcr'])
                if 'bandwidth_normalized' in raw:
                    bandwidth_values.append(raw['bandwidth_normalized'])
                if 'onset_strength' in raw:
                    onset_strength_values.append(raw['onset_strength'])
                if 'rms_variability' in raw:
                    rms_variability_values.append(raw['rms_variability'])
    
    # Calculate dataset statistics
    def compute_stats(values):
        if not values:
            return {'min': 0, 'max': 1, 'mean': 0.5, 'std': 0, 'percentiles': {}}
        arr = np.array(values)
        return {
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'percentiles': {
                '10': float(np.percentile(arr, 10)),
                '25': float(np.percentile(arr, 25)),
                '50': float(np.percentile(arr, 50)),
                '75': float(np.percentile(arr, 75)),
                '90': float(np.percentile(arr, 90))
            }
        }
    
    stats = {
        'brightness': compute_stats(brightness_values),
        'warmth': compute_stats(warmth_values),
        'noisiness': compute_stats(noisiness_values),
        'percussiveness': compute_stats(percussiveness_values),
        'harmonic_ratio': compute_stats(harmonic_ratio_values),
        'percussive_ratio': compute_stats(percussive_ratio_values),
        'harmonicity': compute_stats(harmonicity_values),
        'inharmonicity': compute_stats(inharmonicity_values),
        'pitch_confidence': compute_stats(pitch_confidence_values),
        'pitch_stability': compute_stats(pitch_stability_values),
        'sub_bass_energy': compute_stats(sub_bass_energy_values),
        'bass_energy': compute_stats(bass_energy_values),
        'mid_energy': compute_stats(mid_energy_values),
        'high_energy': compute_stats(high_energy_values),
        'very_high_energy': compute_stats(very_high_energy_values),
        'flatness': compute_stats(flatness_values),
        'zcr': compute_stats(zcr_values),
        'bandwidth': compute_stats(bandwidth_values),
        'onset_strength': compute_stats(onset_strength_values),
        'rms_variability': compute_stats(rms_variability_values)
    }
    
    log(f"Dataset statistics computed:")
    for feature in ['brightness', 'warmth', 'noisiness', 'percussiveness', 
                    'harmonic_ratio', 'harmonicity', 'pitch_confidence']:
        if feature in stats:
            stat = stats[feature]
            log(f"  {feature}:")
            log(f"    range: [{stat['min']:.3f}, {stat['max']:.3f}]")
            log(f"    mean: {stat['mean']:.3f}, std: {stat['std']:.3f}")
            log(f"    percentiles: 25th={stat['percentiles']['25']:.3f}, 50th={stat['percentiles']['50']:.3f}, 75th={stat['percentiles']['75']:.3f}")
    
    # Normalize spectral features to 0-1 based on dataset range
    def normalize_value(value, stat):
        if stat['max'] == stat['min']:
            return 0.5  # If all values are the same, return middle
        return (value - stat['min']) / (stat['max'] - stat['min'])
    
    log("Normalizing features and generating relative tags...")
    for m in meta:
        spec_feat = m.get("spectral_features", {})
        if spec_feat:
            # Store original (absolute) values
            spec_feat['absolute'] = {
                'brightness': spec_feat.get('brightness', 0),
                'warmth': spec_feat.get('warmth', 0),
                'noisiness': spec_feat.get('noisiness', 0),
                'percussiveness': spec_feat.get('percussiveness', 0),
                'harmonic_ratio': spec_feat.get('harmonic_ratio', 0),
                'percussive_ratio': spec_feat.get('percussive_ratio', 0),
                'harmonicity': spec_feat.get('harmonicity', 0),
                'inharmonicity': spec_feat.get('inharmonicity', 0),
                'pitch_confidence': spec_feat.get('pitch_confidence', 0),
                'pitch_stability': spec_feat.get('pitch_stability', 0)
            }
            
            # Replace with normalized (relative) values
            if 'brightness' in spec_feat:
                spec_feat['brightness'] = normalize_value(spec_feat['brightness'], stats['brightness'])
            if 'warmth' in spec_feat:
                spec_feat['warmth'] = normalize_value(spec_feat['warmth'], stats['warmth'])
            if 'noisiness' in spec_feat:
                spec_feat['noisiness'] = normalize_value(spec_feat['noisiness'], stats['noisiness'])
            if 'percussiveness' in spec_feat:
                spec_feat['percussiveness'] = normalize_value(spec_feat['percussiveness'], stats['percussiveness'])
            if 'harmonic_ratio' in spec_feat:
                spec_feat['harmonic_ratio'] = normalize_value(spec_feat['harmonic_ratio'], stats['harmonic_ratio'])
            if 'percussive_ratio' in spec_feat:
                spec_feat['percussive_ratio'] = normalize_value(spec_feat['percussive_ratio'], stats['percussive_ratio'])
            if 'harmonicity' in spec_feat:
                spec_feat['harmonicity'] = normalize_value(spec_feat['harmonicity'], stats['harmonicity'])
            if 'inharmonicity' in spec_feat:
                spec_feat['inharmonicity'] = normalize_value(spec_feat['inharmonicity'], stats['inharmonicity'])
            if 'pitch_confidence' in spec_feat:
                spec_feat['pitch_confidence'] = normalize_value(spec_feat['pitch_confidence'], stats['pitch_confidence'])
            if 'pitch_stability' in spec_feat:
                spec_feat['pitch_stability'] = normalize_value(spec_feat['pitch_stability'], stats['pitch_stability'])
            
            # Normalize raw values for tag generation
            raw = spec_feat.get('raw_values', {})
            if raw:
                normalized_raw = {}
                if 'sub_bass_energy' in raw:
                    normalized_raw['sub_bass_energy'] = normalize_value(raw['sub_bass_energy'], stats['sub_bass_energy'])
                if 'bass_energy' in raw:
                    normalized_raw['bass_energy'] = normalize_value(raw['bass_energy'], stats['bass_energy'])
                if 'mid_energy' in raw:
                    normalized_raw['mid_energy'] = normalize_value(raw['mid_energy'], stats['mid_energy'])
                if 'high_energy' in raw:
                    normalized_raw['high_energy'] = normalize_value(raw['high_energy'], stats['high_energy'])
                if 'very_high_energy' in raw:
                    normalized_raw['very_high_energy'] = normalize_value(raw['very_high_energy'], stats['very_high_energy'])
                if 'flatness' in raw:
                    normalized_raw['flatness'] = normalize_value(raw['flatness'], stats['flatness'])
                if 'zcr' in raw:
                    normalized_raw['zcr'] = normalize_value(raw['zcr'], stats['zcr'])
                if 'bandwidth_normalized' in raw:
                    normalized_raw['bandwidth'] = normalize_value(raw['bandwidth_normalized'], stats['bandwidth'])
                if 'onset_strength' in raw:
                    normalized_raw['onset_strength'] = normalize_value(raw['onset_strength'], stats['onset_strength'])
                if 'rms_variability' in raw:
                    normalized_raw['rms_variability'] = normalize_value(raw['rms_variability'], stats['rms_variability'])
                
                # Keep temporal values for tag generation
                normalized_raw['rms_first_half'] = raw.get('rms_first_half', 0)
                normalized_raw['rms_second_half'] = raw.get('rms_second_half', 0)
                
                spec_feat['normalized_raw'] = normalized_raw
            
            # ===================== GENERATE RELATIVE TAGS ===================== #
            # Now generate tags using PERCENTILE-BASED thresholds on normalized values
            
            frequency_tags = []
            texture_tags = []
            temporal_tags = []
            harmonics_tags = []
            
            normalized_raw = spec_feat.get('normalized_raw', {})
            
            # === FREQUENCY TAGS (using normalized energy values) ===
            if normalized_raw.get('sub_bass_energy', 0) > FREQ_SUB_BASS_THRESHOLD:
                frequency_tags.append('sub_bass')
            if normalized_raw.get('bass_energy', 0) > FREQ_BASS_HEAVY_THRESHOLD:
                frequency_tags.append('bass_heavy')
            if normalized_raw.get('mid_energy', 0) > FREQ_MID_FOCUSED_THRESHOLD:
                frequency_tags.append('mid_focused')
            if normalized_raw.get('high_energy', 0) > FREQ_BRIGHT_HIGH_THRESHOLD or \
               normalized_raw.get('very_high_energy', 0) > FREQ_BRIGHT_VERY_HIGH_THRESHOLD:
                frequency_tags.append('bright')
            if spec_feat.get('brightness', 0.5) < BRIGHTNESS_DARK_THRESHOLD:
                frequency_tags.append('dark')
            if spec_feat.get('brightness', 0.5) > BRIGHTNESS_AIRY_THRESHOLD:
                frequency_tags.append('airy')
            
            # === TEXTURE TAGS (using normalized flatness, zcr, bandwidth) ===
            if normalized_raw.get('flatness', 0.5) < TEXTURE_TONAL_THRESHOLD:
                texture_tags.append('tonal')
            if normalized_raw.get('flatness', 0.5) > TEXTURE_NOISY_THRESHOLD:
                texture_tags.append('noisy')
            if TEXTURE_TEXTURED_MIN < normalized_raw.get('flatness', 0.5) < TEXTURE_TEXTURED_MAX:
                texture_tags.append('textured')
            
            if normalized_raw.get('zcr', 0.5) > TEXTURE_ROUGH_ZCR_THRESHOLD:
                texture_tags.append('rough')
            if normalized_raw.get('bandwidth', 0.5) > TEXTURE_HARSH_BANDWIDTH_RATIO:
                texture_tags.append('harsh')
            if normalized_raw.get('bandwidth', 0.5) < TEXTURE_SMOOTH_BANDWIDTH_RATIO:
                texture_tags.append('smooth')
            
            # === TEMPORAL TAGS (using normalized onset, rms variability) ===
            if normalized_raw.get('onset_strength', 0.5) > TEMPORAL_PERCUSSIVE_ONSET_THRESHOLD:
                temporal_tags.append('percussive')
            if normalized_raw.get('onset_strength', 0.5) < TEMPORAL_SUSTAINED_ONSET_THRESHOLD:
                temporal_tags.append('sustained')
            
            if normalized_raw.get('rms_variability', 0.5) < TEMPORAL_STEADY_RMS_STD_RATIO:
                temporal_tags.append('steady')
            if normalized_raw.get('rms_variability', 0.5) > TEMPORAL_DYNAMIC_RMS_STD_RATIO:
                temporal_tags.append('dynamic')
            
            # Decay/growth detection
            rms_first = normalized_raw.get('rms_first_half', 0)
            rms_second = normalized_raw.get('rms_second_half', 0)
            if rms_first > 0:
                decay_ratio = rms_second / rms_first
                if decay_ratio < TEMPORAL_DECAY_RATIO:
                    temporal_tags.append('decaying')
                elif decay_ratio > (1.0 / TEMPORAL_GROWTH_RATIO):  # Inverse for growth
                    temporal_tags.append('growing')
            
            # === HARMONICS TAGS (using normalized harmonics values) ===
            if spec_feat.get('harmonic_ratio', 0) > HARMONICS_HARMONIC_RATIO_THRESHOLD:
                harmonics_tags.append('harmonic')
            if spec_feat.get('percussive_ratio', 0) > HARMONICS_PERCUSSIVE_RATIO_THRESHOLD:
                harmonics_tags.append('percussive_sound')
            
            if spec_feat.get('pitch_confidence', 0) > HARMONICS_PITCH_CONFIDENCE_THRESHOLD:
                harmonics_tags.append('pitched')
                if spec_feat.get('pitch_stability', 0) > HARMONICS_PITCH_STABILITY_THRESHOLD:
                    harmonics_tags.append('stable_pitch')
                else:
                    harmonics_tags.append('unstable_pitch')
            else:
                harmonics_tags.append('unpitched')
            
            if spec_feat.get('harmonicity', 0.5) > HARMONICS_HARMONICITY_THRESHOLD:
                harmonics_tags.append('highly_harmonic')
            if spec_feat.get('inharmonicity', 0.5) > HARMONICS_INHARMONICITY_THRESHOLD:
                harmonics_tags.append('inharmonic')
            
            # Update tags in metadata
            spec_feat['frequency_tags'] = frequency_tags
            spec_feat['texture_tags'] = texture_tags
            spec_feat['temporal_tags'] = temporal_tags
            spec_feat['harmonics_tags'] = harmonics_tags
            spec_feat['spectral_tags'] = sorted(set(frequency_tags + texture_tags + temporal_tags + harmonics_tags))
            
            # Update combined tags list with new spectral tags
            m['tags'] = sorted(set(m.get('filename_tags', []) + spec_feat['spectral_tags']))
    
    # Log tag generation summary
    total_tags_generated = sum(len(m.get('tags', [])) for m in meta)
    tag_counts = {}
    for m in meta:
        for tag in m.get('tags', []):
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    log(f"\nTag generation summary:")
    log(f"  Total tags generated: {total_tags_generated}")
    log(f"  Unique tags: {len(tag_counts)}")
    log(f"  Top 10 tags: {sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:10]}")

    data_points = []
    for i, m in enumerate(meta):
        data_points.append({
            "x": xs[i],
            "y": ys[i],
            "cluster": int(clusters[i]),
            "group_name": group_names[clusters[i]],
            "name": m["name"],
            "path": m["path"],
            "audio": m["audio"],
            "spec": m["spec"],
            "tags": m["tags"],
            "filename_tags": m.get("filename_tags", []),
            "spectral_tags": m.get("spectral_tags", []),
            "spectral_features": m.get("spectral_features", {}),
            "predicted_tags": m.get("predicted_tags", []),
            "clap_tags": m.get("clap_tags", []),
            "music_tags": m.get("music_tags", {}),  # Add music_tags from Essentia
            "id": m.get("id", f"{int(clusters[i])+1}-0"),
            "group_position": m.get("group_position", 0),
            "neighbors": m.get("neighbors", [])
        })

    # Save data to JSON
    # Convert group_names dict to list for proper JavaScript array access
    group_names_list = [group_names[i] for i in range(N_CLUSTERS)]
    
    data_json = {
        "points": data_points,
        "all_tags": all_tags,
        "n_clusters": N_CLUSTERS,
        "group_names": group_names_list,
        "stats": stats  # Include dataset statistics for UI reference
    }

    with open(DATA_OUT, "w") as f:
        json.dump(data_json, f, indent=2)

    log(f"Saved {DATA_OUT}")

    log("DONE")


# ===================== RUN ===================== #

if __name__=="__main__":
    main()
