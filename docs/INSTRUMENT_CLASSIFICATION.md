# Instrument Classification with OpenL3

## How It Works

OpenL3 generates **embeddings** (numerical representations) of audio, but doesn't directly classify instruments. We extract meaning through:

### 1. **k-Nearest Neighbors (k-NN)**
- Build a reference database of labeled instrument sounds
- Compare new audio to database using cosine similarity
- Vote: what instruments are most similar?

### 2. **Centroid Matching**
- Calculate average embedding for each instrument class
- Compare new audio to each centroid
- Most similar = predicted instrument

### 3. **Supervised Classifier** (Optional)
- Train Random Forest/SVM on OpenL3 embeddings
- Use labeled dataset (NSynth, IRMAS, etc.)
- Best accuracy but requires training

## Quick Start

### Option A: Use Existing Dataset

Download labeled instrument sounds:
```bash
# NSynth dataset (recommended)
# https://magenta.tensorflow.org/datasets/nsynth

# Or IRMAS (music instrument recognition)
# https://www.upf.edu/web/mtg/irmas
```

Build reference database:
```bash
docker run -it --rm --gpus all \
  -v "$PWD:/app" \
  SoundSort:latest \
  python instrument_classifier.py example.wav /app/nsynth_data/
```

### Option B: Build Your Own Reference Database

1. Create directory structure:
```
labeled_instruments/
├── guitar/
│   ├── guitar1.wav
│   ├── guitar2.wav
│   └── ...
├── piano/
│   ├── piano1.wav
│   ├── piano2.wav
│   └── ...
├── drums/
│   └── ...
└── bass/
    └── ...
```

2. Build database:
```bash
docker run -it --rm --gpus all \
  -v "$PWD:/app" \
  SoundSort:latest \
  python instrument_classifier.py test.wav /app/labeled_instruments/
```

This creates `instrument_reference_db.npy` for future use.

## Integration with SoundSort

You can integrate instrument classification into `group.py`:

### Add to Configuration (lines 10-20)
```python
# Instrument Classification
USE_INSTRUMENT_CLASSIFIER = True
INSTRUMENT_REFERENCE_DB = "instrument_reference_db.npy"
```

### Add After OpenL3 Embedding (around line 360)
```python
# After getting embedding
emb_mean = np.mean(emb, axis=0)

# Add instrument classification
if USE_INSTRUMENT_CLASSIFIER and os.path.exists(INSTRUMENT_REFERENCE_DB):
    reference_db = np.load(INSTRUMENT_REFERENCE_DB, allow_pickle=True).item()
    instrument_predictions = classify_instrument_centroid(emb_mean, reference_db)
    
    # Add top 3 predictions to metadata
    meta[i]['instruments'] = [
        {"label": inst, "score": score}
        for inst, score in instrument_predictions[:3]
    ]
```

## Instrument Datasets

### NSynth (Recommended for music)
- **Size**: 300,000+ notes
- **Instruments**: 11 families, 1,000+ specific instruments
- **Format**: 4-second notes at 16kHz
- **Download**: https://magenta.tensorflow.org/datasets/nsynth
- **Classes**: acoustic, electronic, synthetic

### IRMAS (Music clips)
- **Size**: 6,700+ clips
- **Instruments**: 11 predominant instruments
- **Format**: 3-second excerpts from real music
- **Download**: https://www.upf.edu/web/mtg/irmas
- **Classes**: cello, clarinet, flute, acoustic guitar, electric guitar, organ, piano, saxophone, trumpet, violin, voice

### Medley-solos-DB (Solo performances)
- **Size**: 21,000+ clips
- **Instruments**: 8 instruments
- **Format**: Real performance excerpts
- **Classes**: clarinet, distorted electric guitar, female singer, flute, piano, tenor saxophone, trumpet, violin

## Performance Comparison

| Method | Accuracy | Speed | Training Required |
|--------|----------|-------|-------------------|
| Filename tags | Low | Instant | No |
| k-NN (k=5) | Medium | Fast | No |
| Centroid | Medium | Very Fast | No |
| Random Forest | High | Fast | Yes |
| Neural Net | Highest | Medium | Yes |

## Example Output

```json
{
  "name": "guitar_solo.wav",
  "tags": ["guitar", "solo"],
  "predicted_tags": ["guitar", "string", "music"],
  "instruments": [
    {"label": "guitar", "score": 0.89},
    {"label": "bass", "score": 0.34},
    {"label": "violin", "score": 0.28}
  ],
  "neighbors": [...]
}
```

## Advanced: Train Custom Classifier

If you have labeled data, you can train a classifier:

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load your embeddings and labels
X = embeddings  # (n_samples, 6144)
y = labels      # (n_samples,)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
accuracy = clf.score(X_test, y_test)
print(f"Accuracy: {accuracy:.2%}")

# Save model
import joblib
joblib.dump(clf, 'instrument_classifier.pkl')
```

Then use in `group.py`:
```python
import joblib
clf = joblib.load('instrument_classifier.pkl')

# Predict
instrument = clf.predict(emb_mean.reshape(1, -1))[0]
probs = clf.predict_proba(emb_mean.reshape(1, -1))[0]
```

## Summary

**For instrument classification with OpenL3:**

1. ✅ **Best for exploration**: k-NN with reference database (no training)
2. ✅ **Best for accuracy**: Train classifier on labeled dataset
3. ✅ **Best for speed**: Centroid matching
4. ❌ **Don't use**: OpenL3 alone (it doesn't classify)

**Recommended workflow:**
1. Start with k-NN using a small reference database
2. If you need better accuracy, collect more labeled data
3. Train a Random Forest or neural network classifier
4. Integrate into `group.py` for automatic tagging
