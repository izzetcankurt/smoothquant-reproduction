# Reproducing SmoothQuant on a single NVIDIA L4

Reproduction of **SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models**
(Xiao, Lin, Seznec, Wu, Demouth, Han — ICML 2023, [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)),
using the authors' code ([mit-han-lab/smoothquant](https://github.com/mit-han-lab/smoothquant), commit `c61476d`)
on Google Colab Pro.

> Status: work in progress. The tables below are filled in as the experiments finish.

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
| OPT-6.7B | 79.8% / 10.86 | _running_ | _running_ |

### 4.3 Outlier visualization (paper Fig. 4): _pending_
### 4.4 INT8 vs FP16 GEMM speed: _pending_

## 5. Differences from the paper and their explanation
- **Fake vs. real quantization.** As in the authors' public accuracy scripts, INT8 is *simulated* (quantize → dequantize in FP16).
  So accuracy is faithful, but it gives no speedup. Speed is measured separately with real INT8 GEMMs (4.4).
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
  `scripts/viz_outliers.py`, `scripts/bench_int8_gemm.py`, `scripts/colab_setup.sh`, and the compatibility fixes in `docs/compat_notes.md`.
- **The AI assistant also** helped set up the Colab environment, launched experiment runs on the Colab runtime, and drafted this README.
- **Authors' code (unchanged):** smoothing (`smooth.py`), fake quantization (`fake_quant.py`), calibration (`calibration.py`), evaluator logic.
- **My work:** choosing the paper and the experiments, checking the generated code against the paper and the authors' code,
  running and monitoring the experiments, comparing the results with the paper, and the analysis and presentation.
