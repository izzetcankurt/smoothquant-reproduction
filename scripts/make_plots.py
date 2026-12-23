"""Make summary plots from results/*.jsonl (AI-generated). Runs anywhere (CPU).
python scripts/make_plots.py  ->  results/figures/opt_scaling.png, gemm_speedup.png, alpha_sweep.png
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
sizes = ["125m", "350m", "1.3b", "2.7b", "6.7b", "13b"]
params = {"125m": .125, "350m": .35, "1.3b": 1.3, "2.7b": 2.7, "6.7b": 6.7, "13b": 13}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for cfg, (lab, col, mk) in STYLE.items():
    pts = [(params[s], r) for s in sizes for r in rows if r["model"].endswith(s) and r["config"] == cfg]
    if cfg == "sq":  # OPT-350M is post-LN: SmoothQuant not applicable (see README §5)
        pts = [(x, r) for x, r in pts if x != .35]
    xs = [x for x, _ in pts]
    axs[0].plot(xs, [100 * r["lambada_acc"] for _, r in pts], marker=mk, color=col, label=lab)
    axs[1].plot(xs, [r["wiki_ppl"] for _, r in pts], marker=mk, color=col, label=lab)
for ax, t in zip(axs, ["LAMBADA accuracy (%)  ↑", "WikiText-2 perplexity  ↓"]):
    ax.set_xscale("log"); ax.set_xticks(list(params.values())); ax.set_xticklabels(["125M", "350M", "1.3B", "2.7B", "6.7B", "13B"])
    ax.set_xlabel("OPT model size"); ax.set_title(t); ax.grid(alpha=.3); ax.minorticks_off()
axs[1].set_yscale("log"); axs[1].minorticks_off()
axs[1].set_yticks([10, 15, 20, 30, 100, 1000]); axs[1].set_yticklabels(["10", "15", "20", "30", "100", "1000"]); axs[0].legend()
fig.suptitle("OPT family, per-tensor W8A8 (L4; 13B on A100) — naive INT8 breaks from 6.7B on, SmoothQuant does not")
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

# ---- alpha sweep (paper Fig. 10 analogue) ----------------------------------
ref = {r["config"]: r for r in rows if r["model"].endswith("6.7b")}
sw = sorted(load("alpha_sweep.jsonl") + [ref["sq"]], key=lambda r: r["alpha"])
mse = sorted(load("alpha_mse/alpha_mse_opt-6.7b_L20.jsonl"), key=lambda r: r["alpha"])
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
a = [r["alpha"] for r in sw]
axs[0].plot(a, [100 * r["lambada_acc"] for r in sw], "^-", color=STYLE["sq"][1], label="SmoothQuant W8A8")
axs[0].axhline(100 * ref["fp16"]["lambada_acc"], color=STYLE["fp16"][1], ls="--", label="FP16")
axs[0].axhline(100 * ref["naive"]["lambada_acc"], color=STYLE["naive"][1], ls=":", label="naive W8A8 = %.1f%% (below axis)" % (100 * ref["naive"]["lambada_acc"]))
axs[0].set_ylim(65, 85); axs[0].set_title("OPT-6.7B LAMBADA accuracy (%)  ↑"); axs[0].set_xlabel("migration strength α")
axs[0].legend(loc="lower left"); axs[0].grid(alpha=.3)
am = [r["alpha"] for r in mse]
axs[1].plot(am, [r["after"]["act_int8_mse"] for r in mse], "o-", color="#ff7f0e", label="activation X")
axs[1].plot(am, [r["after"]["w_int8_mse"] for r in mse], "s-", color="#2ca02c", label="weight W")
axs[1].axhline(mse[0]["before"]["act_int8_mse"], color="#ff7f0e", ls=":", label="X before smoothing")
axs[1].set_yscale("log"); axs[1].set_xlabel("migration strength α"); axs[1].legend(); axs[1].grid(alpha=.3)
axs[1].set_title("per-tensor INT8 quantization MSE (layer 20 k_proj)  ↓")
fig.suptitle("α moves the quantization difficulty from activations to weights; errors cross at α=0.5 (paper: sweet spot 0.4–0.6, α=0.5 for OPT)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "alpha_sweep.png"), dpi=150)
print("saved opt_scaling.png, gemm_speedup.png, alpha_sweep.png")
