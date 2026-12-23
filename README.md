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
| GPU | A100 80GB (multiple GPUs for 175B / 530B) | 1× NVIDIA L4 24GB (Ada, sm_89), Colab Pro; 1× A100 40GB for the 13B models and Falcon-7B |
| Software | PyTorch 1.12, CUDA 11.3, transformers 4.36 | PyTorch 2.14, CUDA 13.0, transformers 5.24, Python 3.13 |
| Models | OPT up to 175B, BLOOM-176B, GLM-130B, MT-NLG 530B, Llama-2, Mistral… | OPT 125M–13B, Llama-2-7B/13B, Mistral-7B, Falcon-7B |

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
# same, with activation scales calibrated by us instead of the authors' file
python scripts/calib_scales.py --model_path meta-llama/Llama-2-7b-hf --out /content/work/act_scales/llama-2-7b-ours.pt
python scripts/run_ppl.py --model_path meta-llama/Llama-2-7b-hf --act_scales /content/work/act_scales/llama-2-7b-ours.pt --configs sq --alphas 0.85 --out results/ppl_own_calib.jsonl
# Fig. 7: OPT scaling, per-tensor W8A8 (paper's "W8A8" baseline vs SmoothQuant-O2)
python scripts/run_opt_scaling.py --out results/opt_scaling.jsonl
# Fig. 4: activation / weight outliers before and after smoothing
python scripts/viz_outliers.py --model facebook/opt-6.7b --scales opt-6.7b.pt --layer 20 --alpha 0.5
# Fig. 10: alpha sweep (accuracy + X/W quantization error); also in scripts/run_a100_batch.sh (STEPS=23)
python scripts/run_opt_scaling.py --sizes 6.7b --configs sq --alpha 0.3 --out results/alpha_sweep.jsonl   # repeat per alpha
python scripts/viz_outliers.py --model facebook/opt-6.7b --scales opt-6.7b.pt --alpha 0.3 --outdir results/alpha_mse --no_plot
# Tables 2-4: SmoothQuant O1 / O2 / O3 (static) on OPT
python scripts/run_o3.py --sizes 13b,6.7b --levels O1,O2,O3 --out results/o_levels.jsonl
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
| | SmoothQuant W8A8, α=0.85, **our own calibration** | **5.512** | 5.515 | −0.003 |
| Mistral-7B | FP16 (bf16) | **5.253** | 5.253 | 0.000 |
| | naive W8A8 | 5.323 | – | |
| | SmoothQuant W8A8, α=0.8 | **5.279** | 5.277 | +0.002 |
| Llama-2-13B (A100) | FP16 (bf16) | **4.885** | 4.950 (see below) | |
| | naive W8A8 | 4.950 | – | |
| | SmoothQuant W8A8, α=0.85 | **4.928** | 4.929 | −0.001 |
| Falcon-7B (A100) | FP16 (bf16) | **6.590** | 6.590 | 0.000 |
| | naive W8A8 | 6.642 | – | |
| | SmoothQuant W8A8, α=0.6 | **6.629** | 6.629 | 0.000 |

All SmoothQuant numbers of paper Table 7 that fit on one GPU are reproduced to within 0.003.
Llama-2-70B, Falcon-40B and Mixtral-8x7B (>80 GB in FP16) are not run.

**Llama-2-13B FP16.** Our FP16 perplexity is 4.885, not the paper's 4.950. In the paper the SmoothQuant result (4.929) is even *better* than this "FP16" value.
Our naive W8A8 run gives exactly 4.950, so the paper's (and the authors' README's) FP16 entry for Llama-2-13B most likely contains the naive W8A8 number by mistake.
An FP16 perplexity of ~4.88 for Llama-2-13B (WikiText-2, 2048 tokens) is also what other quantization papers report.
With this correction, SmoothQuant costs +0.043 ppl on Llama-2-13B, in line with the other models.

The SmoothQuant rows use the authors' published activation scales, except "our own calibration".
For that row we regenerated the Llama-2-7B scales ourselves with the paper's calibration setting
(512 random Pile-validation samples × 512 tokens, `scripts/calib_scales.py`), so the whole pipeline, calibration included, is reproduced.
The result matches the authors' scales to within 0.001 ([`ppl_own_calib.jsonl`](results/ppl_own_calib.jsonl)).

### 4.2 OPT scaling (paper Fig. 7): per-tensor W8A8, α=0.5
LAMBADA last-token accuracy (first 1000 validation samples, the authors' demo evaluator) / WikiText-2 perplexity.

| Model | FP16 | naive W8A8 | SmoothQuant W8A8 |
|---|---|---|---|
| OPT-125M | 60.5% / 27.66 | 60.1% / 30.52 | 61.1% / 29.47 |
| OPT-350M | 63.9% / 22.00 | 60.6% / 26.09 | 0.0% / 24192 (see 5) |
| OPT-1.3B | 72.1% / 14.62 | 69.9% / 15.84 | 70.4% / 15.02 |
| OPT-2.7B | 75.9% / 12.47 | 74.4% / 13.56 | 75.3% / 12.53 |
| **OPT-6.7B** | 79.8% / 10.86 | **40.4% / 26.67** | **79.6% / 10.88** |
| **OPT-13B** (A100) | 78.7% / 10.13 | **4.7% / 4507** | **78.7% / 10.38** |
| *OPT-13B, authors' demo notebook* | *78.6%* | *4.8%* | *79.3%* |

![OPT scaling](results/figures/opt_scaling.png)

Up to 2.7B, naive W8A8 costs only 1–4 points. At 6.7B it collapses, and at 13B it is near zero, because of the systematic outlier channels that emerge at this scale.
This is the same trend as paper Fig. 7.
SmoothQuant stays at the FP16 level at both 6.7B and 13B.
On OPT-13B we directly reproduce the authors' demo notebook: FP16 78.7% vs 78.6%, naive 4.7% vs 4.8%, SmoothQuant 78.7% vs 79.3%.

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
3D view in the style of paper Fig. 4 (OPT-6.7B). Channels and rows are max-pooled for rendering, so every outlier stays visible.
The Llama-2-7B version is [here](results/figures/outliers3d_Llama-2-7b-hf_L20_a0.85.png).

![OPT-6.7B 3D outliers](results/figures/outliers3d_opt-6.7b_L20_a0.5.png)

### 4.4 Migration strength α (paper Fig. 10)
OPT-6.7B, per-tensor W8A8, α from 0.3 to 0.9.
Left: LAMBADA accuracy ([`alpha_sweep.jsonl`](results/alpha_sweep.jsonl)).
Right: INT8 quantization error of X and W for layer 20 `k_proj` ([`alpha_mse/`](results/alpha_mse/)).

![alpha sweep](results/figures/alpha_sweep.png)

| α | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|
| LAMBADA acc. | 79.8 | **80.6** | 79.6 | 79.9 | 79.3 | 79.5 | 71.1 |
| WikiText-2 ppl | 11.09 | 10.93 | **10.88** | 10.92 | 10.93 | 10.92 | 11.27 |
| MSE X (×1e-5) | 5.2 | 3.8 | 2.7 | 1.9 | 1.4 | 1.0 | 0.7 |
| MSE W (×1e-5) | 1.3 | 1.9 | 2.6 | 3.7 | 5.2 | 7.2 | 10.0 |

(FP16: 79.8 / 10.86, naive W8A8: 40.4 / 26.67.)

- As α grows, the activation error falls monotonically and the weight error rises.
  The two curves cross at α = 0.5, which is the value the paper uses for OPT.
- The paper (OPT-175B, Fig. 10) reports a sweet spot of 0.4–0.6: below 0.4 activations are hard to quantize, above 0.6 weights are.
  At 6.7B the sweet spot is wider. Accuracy stays at the FP16 level from 0.3 to 0.8, and the best perplexity is at α = 0.5.
- At α = 0.9 too much difficulty has moved to the weights and accuracy drops by ~9 points. This is the right-hand edge of the sweet spot.
- The left-hand edge (α too small) is much milder at 6.7B. At α = 0.3 only the perplexity rises (11.09 vs 10.88).
  This is consistent with the smaller outliers at 6.7B: even α = 0.3 already reduces the activation error ~370× (1.9e-2 → 5.2e-5).
- Every α beats naive W8A8 by a wide margin.

### 4.5 Efficiency levels O1 / O2 / O3 (paper Tables 2–4)
The paper defines three SmoothQuant levels, from most accurate to most efficient. All use per-tensor INT8 weights:
- **O1:** per-token dynamic activation scales.
- **O2:** per-tensor dynamic activation scales.
- **O3:** per-tensor **static** activation scales. These are calibrated once, so no max reduction runs at inference time. All the paper's speed numbers use O3.

The authors' public fake-quant code has only dynamic quantization. We added O3 in `scripts/run_o3.py`.
The static scales come from the authors' `get_static_decoder_layer_scales` (512 Pile samples × 512 tokens), computed on the smoothed model.
Values outside the calibrated range are clipped.

LAMBADA accuracy / WikiText-2 perplexity, α = 0.5, A100 ([`o_levels.jsonl`](results/o_levels.jsonl)):

| | FP16 | naive W8A8 | SmoothQuant-O1 | SmoothQuant-O2 | SmoothQuant-O3 |
|---|---|---|---|---|---|
| OPT-6.7B | 79.8% / 10.86 | 40.4% / 26.67 | 79.6% / 10.87 | 79.3% / 10.88 | **80.0% / 10.91** |
| OPT-13B | 78.7% / 10.13 | 4.7% / 4507 | 79.0% / 10.36 | 78.7% / 10.38 | **79.1% / 10.40** |
| *OPT-175B, paper Table 3* | *74.7% / 10.99* | *0.0% / 93080* | *74.7% / 11.11* | *75.0% / 11.14* | *74.6% / 11.17* |

The paper's pattern is reproduced. All three levels keep LAMBADA accuracy at the FP16 level.
Perplexity rises slightly and monotonically from O1 to O3 (OPT-13B: 10.36 → 10.38 → 10.40; paper: 11.11 → 11.14 → 11.17), the cost of coarser, static scales.
The naive W8A8 baseline collapses.
(The FP16 and naive columns are from 4.2. OPT-13B O2 on the A100 equals the 4.2 SmoothQuant run exactly. For OPT-6.7B, 4.2 was run on the L4 and differs by ≤0.3 points.)

### 4.6 INT8 vs FP16 GEMM on the L4 (efficiency)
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
  So accuracy is faithful, but it gives no speedup. Speed is measured separately with real INT8 GEMMs (4.6).
- **No end-to-end latency number.** The authors' real-INT8 path (`torch-int`, CUDA 11.3 / PyTorch 1.12) does not build on today's Colab, and FasterTransformer is deprecated.
  We therefore measure the GEMM level only (4.6). The kernel-level ~2× and the unfused overhead explain why the paper needs fused kernels to reach ~1.5× end to end.
- **Up to OPT-13B instead of OPT-175B.** Most runs use an L4 (24 GB). OPT-13B, Llama-2-13B and Falcon-7B were run on a Colab A100-40GB.
  The 0.6-point gap to the authors' SmoothQuant number on OPT-13B (78.7% vs 79.3%) is within the noise of a 1000-example LAMBADA subset (±1.3% std. error).
- **Two "naive W8A8" settings in the authors' code.** `ppl_eval.py` uses per-channel weights and per-token activations, a mild setting.
  The OPT demo uses per-tensor for both (paper Table 2 "W8A8"). Only the per-tensor setting shows the collapse reported in the paper.
- **SmoothQuant-O3 (static per-tensor) is not in the public fake-quant code.** We implemented it (`scripts/run_o3.py`, 4.5) on top of the authors' calibration and `W8A8Linear`.
- **OPT-350M** uses *post*-LayerNorm (`do_layer_norm_before=False`). SmoothQuant folds `s` into the LayerNorm that feeds the linear layer,
  which assumes pre-LN, so the transformation is no longer equivalent and the model breaks. The authors publish no scales for OPT-350M.
- **Hardware and software.** L4 instead of A100, and newer PyTorch / transformers. The remaining perplexity differences (≤0.002) are within bf16 numerical noise.
- **Scale.** Results for models >13B (OPT-30B…175B, BLOOM-176B, GLM-130B, MT-NLG 530B, Llama-2-70B, Falcon-40B, Mixtral) and the FasterTransformer speedups need multi-GPU A100 nodes and are not reproduced.
- **LLaMA-1 (paper Table 6)** is not run: the original LLaMA weights are no longer officially distributed. Llama-2 (Table 7) is used instead.

## 6. Repository layout
```
scripts/   experiment scripts (see 3)
results/   raw results (*.jsonl), figures
docs/      compatibility notes, paper reference numbers
notebooks/ Colab setup notebook
```

## 7. Use of AI tools
In line with the course rules, this project was done with the help of an AI coding assistant (Claude Code, Anthropic).
- **AI-generated code:** `scripts/run_ppl.py`, `scripts/run_opt_scaling.py` and `scripts/calib_scales.py` (wrappers around the authors' evaluators, quantizers and calibration),
  `scripts/run_o3.py` (SmoothQuant-O3 static quantization), `scripts/run_a100_batch.sh`, `scripts/viz_outliers.py`, `scripts/bench_int8_gemm.py`, `scripts/make_plots.py`, `scripts/colab_setup.sh`, and the compatibility fixes in `docs/compat_notes.md`.
- **The AI assistant also** helped set up the Colab environment, launched experiment runs on the Colab runtime, and drafted this README.
- **Authors' code (unchanged):** smoothing (`smooth.py`), fake quantization (`fake_quant.py`), calibration (`calibration.py`), evaluator logic.
- **My work:** choosing the paper and the experiments, checking the generated code against the paper and the authors' code,
  running and monitoring the experiments, comparing the results with the paper, and the analysis and presentation.
