#!/bin/bash
# Run SoundSort with OpenL3 in the virtual environment

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
if [ -d "openl3_env" ]; then
    echo "[SoundSort] Activating OpenL3 environment..."
    source openl3_env/bin/activate
else
    echo "[SoundSort] ERROR: openl3_env not found!"
    echo "[SoundSort] Please create it with: python3 -m venv openl3_env"
    echo "[SoundSort] Then install requirements: openl3_env/bin/pip install -r requirements.txt"
    exit 1
fi

# Check if required packages are installed
echo "[SoundSort] Checking dependencies..."
python3 -c "import openl3, librosa, soundfile, tensorflow" 2>/dev/null || {
    echo "[SoundSort] Missing dependencies. Installing..."
    pip install -r requirements.txt
}

# Run the grouping script
echo "[SoundSort] Running group.py..."
python3 group.py

# Ask if user wants to start the server
echo ""
read -p "Start web server? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "[SoundSort] Starting server..."
    python3 serve.py
fi
