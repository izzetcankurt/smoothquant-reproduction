#!/usr/bin/env bash
# One-shot environment setup on a fresh Colab GPU runtime.
# Usage (from a notebook cell):  !bash /content/smoothquant-reproduction/scripts/colab_setup.sh
set -euo pipefail
UPSTREAM_COMMIT=c61476d   # mit-han-lab/smoothquant, 2024-07-12

cd /content
[ -d smoothquant ] || git clone -q https://github.com/mit-han-lab/smoothquant.git
git -C smoothquant checkout -q "$UPSTREAM_COMMIT"
pip install -q -e smoothquant --no-deps
pip install -q transformers accelerate datasets zstandard sentencepiece matplotlib

# Calibration set used by the paper: Pile validation (~470 MB)
mkdir -p smoothquant/dataset
[ -f smoothquant/dataset/val.jsonl.zst ] || \
  wget -q -O smoothquant/dataset/val.jsonl.zst \
  https://huggingface.co/datasets/mit-han-lab/pile-val-backup/resolve/main/val.jsonl.zst

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"
echo "setup OK (upstream $UPSTREAM_COMMIT)"
