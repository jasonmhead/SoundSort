#!/bin/bash
# Clean up Docker images and containers for SoundSort

echo "=== Docker Cleanup for SoundSort ==="
echo ""

# Stop and remove containers
echo "1. Stopping and removing containers..."
docker ps -a | grep SoundSort | awk '{print $1}' | xargs -r docker rm -f 2>/dev/null || echo "  No SoundSort containers to remove"

# Remove images
echo ""
echo "2. Removing SoundSort images..."
docker images | grep SoundSort | awk '{print $3}' | xargs -r docker rmi -f 2>/dev/null || echo "  No SoundSort images to remove"

# Optional: Clean up TensorFlow base images (uncomment if you want full cleanup)
# echo ""
# echo "3. Removing TensorFlow base images..."
# docker images | grep tensorflow/tensorflow | grep 2.10.0-gpu | awk '{print $3}' | xargs -r docker rmi -f 2>/dev/null || echo "  No TensorFlow images to remove"

# Clean up dangling images
echo ""
echo "3. Removing dangling images..."
docker image prune -f

# Show remaining images
echo ""
echo "4. Remaining Docker images:"
docker images | head -10

echo ""
echo "=== Cleanup complete! ==="
echo ""
echo "To rebuild and run:"
echo "  ./run_docker.sh"
echo ""
echo "Or use docker-compose:"
echo "  docker-compose up --build"
