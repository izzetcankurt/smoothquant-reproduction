"""Make summary plots from results/*.jsonl (AI-generated). Runs anywhere (CPU).
python scripts/make_plots.py  ->  results/figures/opt_scaling.png, gemm_speedup.png
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(R, "figures"); os.makedirs(FIG, exist_ok=True)
load = lambda f: [json.loads(l) for l in open(os.path.join(R, f)) if l.strip()]
STYLE = {"fp16": ("FP16", "#444444", "o"), "naive": ("naive W8A8", "#d62728", "s"), "sq": ("SmoothQuant W8A8", "#1f77b4", "^")}

# ---- OPT scaling ---------------------------------------------------------
rows = load("opt_scaling.jsonl")
sizes = ["125m", "350m", "1.3b", "2.7b", "6.7b"]
params = {"125m": .125, "350m": .35, "1.3b": 1.3, "2.7b": 2.7, "6.7b": 6.7}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for cfg, (lab, col, mk) in STYLE.items():
    pts = [(params[s], r) for s in sizes for r in rows if r["model"].endswith(s) and r["config"] == cfg]
    if cfg == "sq":  # OPT-350M is post-LN: SmoothQuant not applicable (see README §5)
        pts = [(x, r) for x, r in pts if x != .35]
    xs = [x for x, _ in pts]
    axs[0].plot(xs, [100 * r["lambada_acc"] for _, r in pts], marker=mk, color=col, label=lab)
    axs[1].plot(xs, [r["wiki_ppl"] for _, r in pts], marker=mk, color=col, label=lab)
for ax, t in zip(axs, ["LAMBADA accuracy (%)  ↑", "WikiText-2 perplexity  ↓"]):
    ax.set_xscale("log"); ax.set_xticks(list(params.values())); ax.set_xticklabels(["125M", "350M", "1.3B", "2.7B", "6.7B"])
    ax.set_xlabel("OPT model size"); ax.set_title(t); ax.grid(alpha=.3); ax.minorticks_off()
axs[1].set_yscale("log"); axs[1].minorticks_off()
axs[1].set_yticks([10, 15, 20, 30]); axs[1].set_yticklabels(["10", "15", "20", "30"]); axs[0].legend()
fig.suptitle("OPT family, per-tensor W8A8 (NVIDIA L4) — naive INT8 breaks at 6.7B, SmoothQuant does not")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "opt_scaling.png"), dpi=150)

# ---- INT8 vs FP16 GEMM -----------------------------------------------------
g = load("gemm_bench.jsonl")
layers = list(dict.fromkeys(r["layer"] for r in g))
fig, axs = plt.subplots(1, len(layers), figsize=(4 * len(layers), 3.8), sharey=True)
for ax, L in zip(axs, layers):
    rs = [r for r in g if r["layer"] == L]; M = [r["M"] for r in rs]
    ax.plot(M, [r["speedup_gemm"] for r in rs], "o-", label="INT8 GEMM (TN layout)")
    ax.plot(M, [r["speedup_gemm_nn"] for r in rs], "s--", label="INT8 GEMM (NN layout)")
    ax.plot(M, [r["speedup_full"] for r in rs], "^-", label="INT8 + unfused quant/dequant")
    ax.axhline(1, color="k", lw=.8); ax.axhline(2, color="gray", lw=.6, ls=":")
    ax.set_xscale("log", base=2); ax.set_title(L, fontsize=9); ax.set_xlabel("tokens M"); ax.grid(alpha=.3)
axs[0].set_ylabel("speedup vs FP16 GEMM"); axs[0].legend(fontsize=8)
fig.suptitle("NVIDIA L4: INT8 tensor-core GEMM vs FP16 (torch._int_mm / cuBLAS)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "gemm_speedup.png"), dpi=150)
print("saved opt_scaling.png, gemm_speedup.png")
