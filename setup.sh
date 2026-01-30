#!/bin/bash
# Complete setup script for SoundSort

set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║          SoundSort - Complete Setup              ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Check Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker not found. Please install Docker first."
    exit 1
fi
echo "✅ Docker found"

# Check nvidia-docker
if docker run --rm --gpus all nvidia/cuda:11.2.0-base-ubuntu20.04 nvidia-smi &> /dev/null 2>&1; then
    echo "✅ GPU accessible in Docker"
else
    echo "⚠️  GPU not accessible in Docker (will use CPU)"
    echo "   Install nvidia-docker2 for GPU support"
fi

echo "Checking for existing Docker image..."

# Check if image already exists
if docker image inspect soundsort:latest &> /dev/null; then
    echo "✅ soundsort:latest image found (using cached version)"
else
    echo "Building Docker image with layer caching..."
    echo "Note: First build takes ~5 minutes, rebuilds are much faster!"
    echo ""
    docker build -t soundsort:latest .
fi

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                    Setup Complete!                      ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "To run SoundSort:"
echo "  ./run_docker.sh"
echo ""
echo "Or with docker-compose:"
echo "  docker-compose up"
echo ""
echo "To test GPU:"
echo "  ./test_docker_gpu.sh"
echo ""
echo "Cache info:"
echo "  - Pip packages: cached in Docker layers"
echo "  - OpenL3 models: cached in Docker layer"
echo "  - Requirements only rebuild if requirements.txt changes"
echo "  - Python files don't trigger rebuild (they're mounted)"
echo ""
