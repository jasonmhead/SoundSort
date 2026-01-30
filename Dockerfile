# SoundSort Dockerfile
# Based on TensorFlow GPU for OpenL3 audio embeddings
# This image only contains dependencies - application files are mounted at runtime

FROM tensorflow/tensorflow:2.10.0-gpu

WORKDIR /app

# Set environment variables for better GPU compatibility
ENV DEBIAN_FRONTEND=noninteractive
ENV TF_FORCE_GPU_ALLOW_GROWTH=true
ENV TF_CPP_MIN_LOG_LEVEL=2

# Install system dependencies (this layer rarely changes)
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    libsndfile1-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip (this layer rarely changes)
RUN pip install --upgrade pip

# Copy requirements file FIRST (before code changes)
# This creates a separate layer that only rebuilds if requirements.txt changes
COPY requirements.txt /app/requirements.txt

# Install Python dependencies
# Docker will cache this layer unless requirements.txt changes
RUN pip install -r requirements.txt

# Download OpenL3 models to a separate cacheable layer
# This only re-runs if the previous layers change
RUN python -c "import openl3; openl3.models.load_audio_embedding_model(input_repr='mel256', content_type='music', embedding_size=6144)"

# Create cache directories
RUN mkdir -p /app/cache /app/audio_cache

# DO NOT COPY application files - they will be mounted as volumes
# This allows you to edit files without rebuilding the container

# Expose port for web server
EXPOSE 8000

# Default command (can be overridden)
CMD ["python", "group.py"]
