#!/bin/bash

IMAGE=tensorflow/tensorflow:2.10.0-gpu
WORKDIR=/workspace

docker run -it --rm \
  --gpus all \
  -v "$PWD":"$WORKDIR" \
  -w "$WORKDIR" \
  $IMAGE \
  bash -c "

    pip install --upgrade pip &&

    pip install \
      openl3 \
      librosa \
      soundfile &&

    python -m openl3.models &&

    bash
  "
