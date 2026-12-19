# Reproducing SmoothQuant on a single NVIDIA L4

Reproduction of **SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models**
(Xiao, Lin, Seznec, Wu, Demouth, Han — ICML 2023, [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)),
using the authors' code ([mit-han-lab/smoothquant](https://github.com/mit-han-lab/smoothquant), commit `c61476d`)
on Google Colab Pro.

**Summary.** On one NVIDIA L4 we reproduce the paper's accuracy claims within ±0.002 perplexity (Llama-2-7B, Mistral-7B).
We also reproduce the *emergence* of activation outliers: naive per-tensor W8A8 drops OPT-6.7B from 79.8% to 40.4% LAMBADA accuracy, while SmoothQuant keeps 79.6%.
Real INT8 tensor-core GEMMs are ~2× faster than FP16 on the L4. The end-to-end gain, however, depends on fusing quantization into the kernels, which is what the paper's CUTLASS / FasterTransformer integration does.

## 1. What the paper claims
- LLM activations have a few **outlier channels**, which make INT8 activation quantization hard. Weights are easy to quantize.
- SmoothQuant moves part of the difficulty from activations to weights. It uses an offline, mathematically equivalent per-channel scaling
  `Y = (X diag(s)^-1) · (diag(s) W)`, with `s_j = max|X_j|^α / max|W_j|^(1-α)`.
- This enables **W8A8** (INT8 weights *and* activations, all GEMMs in INT8) with negligible accuracy loss, up to 1.56× speedup and 2× memory reduction.

## 2. Environment
| | Paper | This reproduction |
|---|---|---|
| GPU | A100 80GB (multiple GPUs for 175B / 530B) | 1× NVIDIA L4 24GB (Ada, sm_89), Colab Pro |
| Software | PyTorch 1.12, CUDA 11.3, transformers 4.36 | PyTorch 2.14, CUDA 13.0, transformers 5.24, Python 3.13 |
| Models | OPT up to 175B, BLOOM-176B, GLM-130B, MT-NLG 530B, Llama-2, Mistral… | OPT 125M–6.7B, Llama-2-7B, Mistral-7B |

The differences in versions required some compatibility fixes. They are listed in [`docs/compat_notes.md`](docs/compat_notes.md).

## 3. How to run
On a Colab GPU runtime (L4):
```bash
!git clone https://github.com/izzetcankurt/smoothquant-reproduction.git /content/smoothquant-reproduction
!bash /content/smoothquant-reproduction/scripts/colab_setup.sh
# Hugging Face login (Llama-2 and Mistral are gated)
from huggingface_hub import notebook_login; notebook_login()
```
Then run the experiments (`PYTHONPATH=/content/smoothquant`):
```bash
# Table 7: WikiText-2 perplexity, per-channel W / per-token A
python scripts/run_ppl.py --model_path meta-llama/Llama-2-7b-hf --act_scales llama-2-7b.pt --alphas 0.85 --out results/ppl_main.jsonl
python scripts/run_ppl.py --model_path mistralai/Mistral-7B-v0.1 --act_scales Mistral-7B-v0.1.pt --alphas 0.8 --out results/ppl_main.jsonl
# Fig. 7: OPT scaling, per-tensor W8A8 (paper's "W8A8" baseline vs SmoothQuant-O2)
python scripts/run_opt_scaling.py --out results/opt_scaling.jsonl
# Fig. 4: activation / weight outliers before and after smoothing
python scripts/viz_outliers.py --model facebook/opt-6.7b --scales opt-6.7b.pt --layer 20 --alpha 0.5
# Efficiency: INT8 vs FP16 GEMM
python scripts/bench_int8_gemm.py
# Summary plots (runs on CPU)
python scripts/make_plots.py
```

## 4. Results

### 4.1 WikiText-2 perplexity (paper Table 7; seq. length 2048, full test set)
| Model | Method | This repro (L4) | Paper | Δ |
|---|---|---|---|---|
| Llama-2-7B | FP16 (bf16) | **5.473** | 5.474 | −0.001 |
| | naive W8A8 | 5.582 | – | |
| | SmoothQuant W8A8, α=0.85 | **5.513** | 5.515 | −0.002 |
| Mistral-7B | FP16 (bf16) | **5.253** | 5.253 | 0.000 |
| | naive W8A8 | 5.323 | – | |
| | SmoothQuant W8A8, α=0.8 | **5.279** | 5.277 | +0.002 |

### 4.2 OPT scaling (paper Fig. 7): per-tensor W8A8, α=0.5
LAMBADA last-token accuracy (first 1000 validation samples, the authors' demo evaluator) / WikiText-2 perplexity.

| Model | FP16 | naive W8A8 | SmoothQuant W8A8 |
|---|---|---|---|
| OPT-125M | 60.5% / 27.66 | 60.1% / 30.52 | 61.1% / 29.47 |
| OPT-350M | 63.9% / 22.00 | 60.6% / 26.09 | 0.0% / 24192 (see 5) |
| OPT-1.3B | 72.1% / 14.62 | 69.9% / 15.84 | 70.4% / 15.02 |
| OPT-2.7B | 75.9% / 12.47 | 74.4% / 13.56 | 75.3% / 12.53 |
| **OPT-6.7B** | 79.8% / 10.86 | **40.4% / 26.67** | **79.6% / 10.88** |

![OPT scaling](results/figures/opt_scaling.png)

Up to 2.7B, naive W8A8 costs only 1–4 points. At 6.7B it collapses, because of the systematic outlier channels that emerge at this scale.
This is the same trend as paper Fig. 7 and the authors' OPT-13B demo (FP16 78.6%, naive 4.8%, SmoothQuant 79.3%).
SmoothQuant stays within 0.2 points of FP16 at 6.7B.

### 4.3 Activation outliers before and after smoothing (paper Fig. 4)
Input of `k_proj`, layer 20, 234–247 tokens of Pile validation text:

| | OPT-6.7B (α=0.5) before → after | Llama-2-7B (α=0.85) before → after |
|---|---|---|
| max \|X\| | 61.7 → 2.28 | 13.1 → 1.33 |
| largest / median channel max of X | 27.9× → 7.3× | 10.9× → 2.7× |
| largest / median channel max of W | 2.5× → 4.8× | 3.2× → 14.9× |
| per-tensor INT8 MSE of X | 1.9e-2 → 2.7e-5 | 8.7e-4 → 9.1e-6 |
| per-tensor INT8 MSE of W | 1.3e-7 → 2.6e-5 | 5.6e-7 → 7.1e-5 |

![OPT-6.7B channel max](results/figures/outliers_channelmax_opt-6.7b_L20_a0.5.png)

Smoothing moves the difficulty from X to W. The activation error drops by ~700× (OPT), while the weight error grows, as the method intends.
With α=0.5 both end up about equally hard (2.7e-5 vs 2.6e-5).
3D views in the paper's style: [`outliers3d_*.png`](results/figures/).

### 4.4 INT8 vs FP16 GEMM on the L4 (efficiency)
`torch._int_mm` (cuBLAS INT8 tensor cores) vs FP16 `matmul`, on the shapes of real linear layers ([`gemm_bench.jsonl`](results/gemm_bench.jsonl)):

![GEMM speedup](results/figures/gemm_speedup.png)

- **The INT8 GEMM itself is ~2× faster** for M ≥ 2048 tokens (≈110–119 TOPS vs ≈55–70 TFLOPS).
  This matches the 2× peak ratio of the L4's tensor cores (242 INT8 TOPS vs 121 FP16 TFLOPS dense); both reach ~50% of peak.
- **Operand layout matters a lot.** With the weight in `nn.Linear` layout (N×K, i.e. a "TN" GEMM), INT8 is fast.
  If the weight is materialized as K×N row-major ("NN"), cuBLAS falls back to a slow path and INT8 becomes 2–3.5× *slower* than FP16.
  Our first benchmark version had this mistake.
- **Unfused quantize/dequantize eats most of the gain.** Doing per-token quantization of X and dequantization of the INT32 output as separate PyTorch ops brings the speedup down to ~0.3–1.7×.
  The paper avoids this with CUTLASS kernels that fuse (de)quantization into the GEMM epilogue, and with FasterTransformer. This is why it reports end-to-end 1.51× (PyTorch) and 1.56× (FasterTransformer).
- The Llama-2 small-M points (up to 5×) come from a slow FP16 kernel choice at small M (6.7 TFLOPS), not from INT8 being 5× faster.

## 5. Differences from the paper and their explanation
- **Fake vs. real quantization.** As in the authors' public accuracy scripts, INT8 is *simulated* (quantize → dequantize in FP16).
  So accuracy is faithful, but it gives no speedup. Speed is measured separately with real INT8 GEMMs (4.4).
- **No end-to-end latency number.** The authors' real-INT8 path (`torch-int`, CUDA 11.3 / PyTorch 1.12) does not build on today's Colab, and FasterTransformer is deprecated.
  We therefore measure the GEMM level only (4.4). The kernel-level ~2× and the unfused overhead explain why the paper needs fused kernels to reach ~1.5× end to end.
- **OPT-6.7B instead of OPT-13B/175B.** 13B in FP16 (26 GB) does not fit in the L4's 24 GB. 6.7B is the smallest size where the outlier collapse appears, so the qualitative result is reproduced.
- **Two "naive W8A8" settings in the authors' code.** `ppl_eval.py` uses per-channel weights and per-token activations, a mild setting.
  The OPT demo uses per-tensor for both (paper Table 2 "W8A8"). Only the per-tensor setting shows the collapse reported in the paper.
- **SmoothQuant-O3 (static per-tensor) is not in the public fake-quant code.** Only O1/O2-style dynamic quantization is reproduced.
- **OPT-350M** uses *post*-LayerNorm (`do_layer_norm_before=False`). SmoothQuant folds `s` into the LayerNorm that feeds the linear layer,
  which assumes pre-LN, so the transformation is no longer equivalent and the model breaks. The authors publish no scales for OPT-350M.
- **Hardware and software.** L4 instead of A100, and newer PyTorch / transformers. The remaining perplexity differences (≤0.002) are within bf16 numerical noise.
- **Scale.** Results for models >7B (OPT-13B…175B, BLOOM, GLM, MT-NLG) and the FasterTransformer speedups need multi-GPU A100 nodes and are not reproduced.

## 6. Repository layout
```
scripts/   experiment scripts (see 3)
results/   raw results (*.jsonl), figures
docs/      compatibility notes, paper reference numbers
notebooks/ Colab setup notebook
```

## 7. Use of AI tools
In line with the course rules, this project was done with the help of an AI coding assistant (Claude Code, Anthropic).
- **AI-generated code:** `scripts/run_ppl.py` and `scripts/run_opt_scaling.py` (wrappers around the authors' evaluators and quantizers),
  `scripts/viz_outliers.py`, `scripts/bench_int8_gemm.py`, `scripts/make_plots.py`, `scripts/colab_setup.sh`, and the compatibility fixes in `docs/compat_notes.md`.
- **The AI assistant also** helped set up the Colab environment, launched experiment runs on the Colab runtime, and drafted this README.
- **Authors' code (unchanged):** smoothing (`smooth.py`), fake quantization (`fake_quant.py`), calibration (`calibration.py`), evaluator logic.
- **My work:** choosing the paper and the experiments, checking the generated code against the paper and the authors' code,
  running and monitoring the experiments, comparing the results with the paper, and the analysis and presentation.
