#!/usr/bin/env bash
# Experiments that need a big GPU (run on Colab A100 80GB), run as one job chain.
# Each step appends JSONL to results/; a failing step does not stop the next one.
# Usage: STEPS=123456 bash scripts/run_a100_batch.sh > results/logs/batch.log 2>&1
# Steps 1 and 6 need >= 40/80 GB (A100); steps 2-5 fit on an L4 (24 GB).
set -uo pipefail
cd /content/smoothquant-reproduction
export PYTHONPATH=/content/smoothquant
R=results; mkdir -p $R/logs $R/alpha_mse /content/work/act_scales
STEPS=${STEPS:-123456}
step() { echo "=== [$(date +%H:%M:%S)] $*"; }
want() { [[ $STEPS == *$1* ]]; }

if want 1; then
step "1. OPT-13B fp16/naive/sq (authors' demo model)"
python scripts/run_opt_scaling.py --sizes 13b --out $R/opt_scaling.jsonl
fi

if want 2; then
step "2. alpha sweep, OPT-6.7B SmoothQuant W8A8 (per-tensor)"
for a in 0.3 0.4 0.6 0.7 0.8 0.9; do
  python scripts/run_opt_scaling.py --sizes 6.7b --configs sq --alpha $a --out $R/alpha_sweep.jsonl
done
fi

if want 3; then
step "3. alpha sweep, quantization error of X and W (k_proj, layer 20)"
for a in ${MSE_ALPHAS:-0.3 0.4 0.5 0.6 0.7 0.8 0.9}; do
  python scripts/viz_outliers.py --model facebook/opt-6.7b --scales opt-6.7b.pt --alpha $a --outdir $R/alpha_mse --no_plot
done
fi

if want 4; then
step "4. regenerate outlier figures (fixed 3D rendering)"
python scripts/viz_outliers.py --model facebook/opt-6.7b --scales opt-6.7b.pt --alpha 0.5 --outdir $R/figures
python scripts/viz_outliers.py --model meta-llama/Llama-2-7b-hf --scales llama-2-7b.pt --alpha 0.85 --outdir $R/figures
fi

if want 5; then
step "5. Llama-2-7B with OUR calibration (Pile val 512x512)"
python scripts/calib_scales.py --model_path meta-llama/Llama-2-7b-hf --out /content/work/act_scales/llama-2-7b-ours.pt
python scripts/run_ppl.py --model_path meta-llama/Llama-2-7b-hf --act_scales /content/work/act_scales/llama-2-7b-ours.pt \
  --configs sq --alphas 0.85 --out $R/ppl_own_calib.jsonl
fi

if want 6; then
step "6. OPT-30B fp16/naive/sq (fits in 80 GB)"
python scripts/run_opt_scaling.py --sizes 30b --out $R/opt_scaling.jsonl
fi

step "ALL DONE"
