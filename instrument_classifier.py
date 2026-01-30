#!/usr/bin/env python3
"""
Instrument Classifier using OpenL3 embeddings + k-NN
"""
import numpy as np
import openl3
import librosa

# Reference instrument database (you'd expand this)
INSTRUMENT_REFERENCE = {
    # Format: "label": [list of reference audio embeddings]
    "guitar": [],
    "piano": [],
    "drums": [],
    "bass": [],
    "violin": [],
    "flute": [],
    "trumpet": [],
    "vocals": []
}

def classify_instrument_knn(audio_embedding, reference_db, k=5):
    """
    Classify instrument using k-nearest neighbors in embedding space
    
    Args:
        audio_embedding: OpenL3 embedding for query audio
        reference_db: Dictionary of {instrument: [embeddings]}
        k: Number of neighbors to consider
    
    Returns:
        List of (instrument, confidence) tuples
    """
    from sklearn.neighbors import KNeighborsClassifier
    
    # Build training data from reference database
    X_train = []
    y_train = []
    
    for instrument, embeddings in reference_db.items():
        for emb in embeddings:
            X_train.append(emb)
            y_train.append(instrument)
    
    if not X_train:
        return []
    
    X_train = np.array(X_train)
    
    # Train k-NN classifier
    knn = KNeighborsClassifier(n_neighbors=min(k, len(X_train)), metric='cosine')
    knn.fit(X_train, y_train)
    
    # Predict with probabilities
    probs = knn.predict_proba(audio_embedding.reshape(1, -1))[0]
    classes = knn.classes_
    
    # Sort by confidence
    results = [(classes[i], float(probs[i])) for i in range(len(classes))]
    results.sort(key=lambda x: x[1], reverse=True)
    
    return results


def classify_instrument_centroid(audio_embedding, reference_db):
    """
    Classify instrument by comparing to centroid of each instrument class
    
    Args:
        audio_embedding: OpenL3 embedding for query audio
        reference_db: Dictionary of {instrument: [embeddings]}
    
    Returns:
        List of (instrument, similarity) tuples
    """
    results = []
    
    # Normalize query embedding
    audio_emb_norm = audio_embedding / (np.linalg.norm(audio_embedding) + 1e-10)
    
    for instrument, embeddings in reference_db.items():
        if not embeddings:
            continue
        
        # Compute centroid of reference embeddings
        centroid = np.mean(embeddings, axis=0)
        centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
        
        # Cosine similarity
        similarity = float(np.dot(audio_emb_norm, centroid_norm))
        results.append((instrument, similarity))
    
    # Sort by similarity
    results.sort(key=lambda x: x[1], reverse=True)
    
    return results


def build_reference_database(labeled_audio_dir, model):
    """
    Build reference database from labeled audio files
    
    Expected directory structure:
    labeled_audio_dir/
        guitar/
            file1.wav
            file2.wav
        piano/
            file1.wav
            file2.wav
        ...
    
    Args:
        labeled_audio_dir: Path to directory with instrument folders
        model: OpenL3 model
    
    Returns:
        Dictionary of {instrument: [embeddings]}
    """
    import os
    from tqdm import tqdm
    
    reference_db = {}
    
    for instrument in os.listdir(labeled_audio_dir):
        instrument_dir = os.path.join(labeled_audio_dir, instrument)
        if not os.path.isdir(instrument_dir):
            continue
        
        print(f"Processing {instrument}...")
        embeddings = []
        
        for audio_file in tqdm(os.listdir(instrument_dir)):
            if not audio_file.lower().endswith(('.wav', '.mp3', '.flac')):
                continue
            
            audio_path = os.path.join(instrument_dir, audio_file)
            
            try:
                # Load audio
                y, sr = librosa.load(audio_path, sr=48000, mono=True, duration=2.0)
                
                # Get embedding
                emb, _ = openl3.get_audio_embedding(
                    y, sr,
                    model=model,
                    input_repr="mel256",
                    content_type="music",
                    embedding_size=6144,
                    center=True,
                    hop_size=1.0
                )
                
                # Average across time
                emb_mean = np.mean(emb, axis=0)
                embeddings.append(emb_mean)
                
            except Exception as e:
                print(f"  Error processing {audio_file}: {e}")
                continue
        
        reference_db[instrument] = embeddings
        print(f"  Loaded {len(embeddings)} examples")
    
    return reference_db


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python instrument_classifier.py <audio_file> [reference_db_dir]")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    reference_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Load OpenL3 model
    print("Loading OpenL3 model...")
    model = openl3.models.load_audio_embedding_model(
        input_repr="mel256",
        content_type="music",
        embedding_size=6144
    )
    
    # Load query audio
    print(f"Loading {audio_file}...")
    y, sr = librosa.load(audio_file, sr=48000, mono=True, duration=2.0)
    
    # Get embedding
    print("Generating embedding...")
    emb, _ = openl3.get_audio_embedding(
        y, sr,
        model=model,
        input_repr="mel256",
        content_type="music",
        embedding_size=6144,
        center=True,
        hop_size=1.0
    )
    emb_mean = np.mean(emb, axis=0)
    
    # Build or load reference database
    if reference_dir:
        print(f"\nBuilding reference database from {reference_dir}...")
        reference_db = build_reference_database(reference_dir, model)
        
        # Save for future use
        np.save("instrument_reference_db.npy", reference_db)
    else:
        print("\nNo reference database provided.")
        print("Use: python instrument_classifier.py <audio_file> <reference_db_dir>")
        print("\nReference directory should contain folders named after instruments,")
        print("each containing example audio files of that instrument.")
        sys.exit(0)
    
    # Classify
    print("\nClassifying instrument...")
    results = classify_instrument_centroid(emb_mean, reference_db)
    
    print("\nTop predictions:")
    for instrument, score in results[:5]:
        print(f"  {instrument:15s} {score:.3f}")
