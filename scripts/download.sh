#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.19 GB
# Estimated disk usage after extraction: 0.39 GB
#
set -e

cd /home/user

mkdir -p data/downloads/deit_tiny_patch16_224.fb_in1k

if [ ! -e data/downloads/cifar-100-python ]; then
  mkdir -p data/downloads
  curl -L --fail -o data/downloads/cifar-100-python.tar.gz \
    https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
  tar -xzf data/downloads/cifar-100-python.tar.gz -C data/downloads
fi

if [ ! -e data/downloads/deit_tiny_patch16_224.fb_in1k/model.safetensors ]; then
  curl -L --fail -o data/downloads/deit_tiny_patch16_224.fb_in1k/model.safetensors \
    https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/main/model.safetensors
fi
