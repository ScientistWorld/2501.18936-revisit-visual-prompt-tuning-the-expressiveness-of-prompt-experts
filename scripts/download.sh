#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. Idempotent: every step is skipped when its
# output already exists. Needs only bash, curl, tar, sha256sum and python3
# (standard library) -- no numpy/torch.
#
# Estimated download size: ~0.51 GB (CIFAR-100 tarball 0.16 GB + ViT-B/16 0.34 GB)
# Estimated disk usage after preparation: ~0.39 GB (the tarball is deleted)
#
# What ends up in data/downloads/:
#   cifar100_vtab1k/   the 1,000 labelled training images (train800 + val200, plus the
#                      train200 subset), 5,000 labelled dev images, and the 10,000
#                      CIFAR-100 test images WITHOUT labels. The rest of the CIFAR-100
#                      train split and the test labels are not kept.
#   vit_base_patch16_224.orig_in21k/   frozen ViT-B/16 ImageNet-21k backbone (timm).
set -euo pipefail

cd /home/user

CIFAR_URL_PRIMARY="https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR_URL_MIRROR="https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz"
CIFAR_TGZ_MD5="eb9058c3a382ffc7106e4002c42a8d85"

VIT_DIR="data/downloads/vit_base_patch16_224.orig_in21k"
VIT_URL="https://huggingface.co/timm/vit_base_patch16_224.orig_in21k/resolve/main"
VIT_SHA256="1cf14745201dfaffba38831c7cc1003c51618569d0a5dd31a895fe604c427253"

mkdir -p data/downloads

# --- CIFAR-100 (VTAB-1k-style subsets) ---------------------------------------
OUT="data/downloads/cifar100_vtab1k"
if [ ! -f "$OUT/meta.json" ]; then
  TMP="$(mktemp -d data/downloads/.cifar100_tmp.XXXXXX)"
  trap 'rm -rf "$TMP"' EXIT
  curl -L --fail --retry 3 -o "$TMP/cifar-100-python.tar.gz" "$CIFAR_URL_PRIMARY" \
    || curl -L --fail --retry 3 -o "$TMP/cifar-100-python.tar.gz" "$CIFAR_URL_MIRROR"
  echo "$CIFAR_TGZ_MD5  $TMP/cifar-100-python.tar.gz" | md5sum -c -
  tar -xzf "$TMP/cifar-100-python.tar.gz" -C "$TMP"
  rm -rf "$OUT"
  python3 data/prepare_cifar100_vtab1k.py --cifar-dir "$TMP/cifar-100-python" --out-dir "$OUT"
  rm -rf "$TMP"   # deletes the tarball and the labelled test file
  trap - EXIT
fi

# --- ViT-B/16 supervised ImageNet-21k backbone (the paper's backbone) --------
mkdir -p "$VIT_DIR"
if [ ! -f "$VIT_DIR/model.safetensors" ]; then
  curl -L --fail --retry 3 -o "$VIT_DIR/model.safetensors.part" "$VIT_URL/model.safetensors"
  mv "$VIT_DIR/model.safetensors.part" "$VIT_DIR/model.safetensors"
fi
if [ ! -f "$VIT_DIR/config.json" ]; then
  curl -L --fail --retry 3 -o "$VIT_DIR/config.json" "$VIT_URL/config.json"
fi
echo "$VIT_SHA256  $VIT_DIR/model.safetensors" | sha256sum -c -
