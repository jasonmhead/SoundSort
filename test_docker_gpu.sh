#!/bin/bash
# Test Docker GPU access

set -e

echo "Testing Docker GPU access..."
echo ""

docker run --rm --gpus all tensorflow/tensorflow:2.10.0-gpu \
  python -c "
import tensorflow as tf
print('TensorFlow version:', tf.__version__)
print('GPU devices:', tf.config.list_physical_devices('GPU'))
print('')
if tf.config.list_physical_devices('GPU'):
    print('✓ GPU is accessible!')
else:
    print('✗ GPU not found')
"
