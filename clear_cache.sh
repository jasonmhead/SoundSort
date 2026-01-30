#!/bin/bash
# Manually clear cache to force rebuild
# Note: ./run_docker.sh will automatically detect and clear old cache

set -e

echo "╔════════════════════════════════════════════╗"
echo "║      SoundSort Cache Cleaner                ║"
echo "╚════════════════════════════════════════════╝"
echo ""
echo "Manually clearing cache..."
echo ""

# Check if running as root or with sudo
if [ "$EUID" -eq 0 ]; then
    echo "✓ Running with elevated privileges"
    rm -rf cache/ audio_cache/ soundsort_data.json
    echo "✓ Cache cleared successfully"
else
    echo "Attempting to clear cache..."
    
    # Try without sudo first
    if rm -rf cache/ audio_cache/ soundsort_data.json 2>/dev/null; then
        echo "✓ Cache cleared successfully"
    else
        echo ""
        echo "⚠ Permission denied. Cache files are owned by Docker."
        echo ""
        echo "Options:"
        echo "  1. Run with sudo: sudo ./clear_cache.sh"
        echo "  2. Just run ./run_docker.sh (it will auto-clear if needed)"
        echo ""
        exit 1
    fi
fi

echo ""
echo "✓ Cache cleared"
echo ""
echo "Next step: ./run_docker.sh"
echo ""
