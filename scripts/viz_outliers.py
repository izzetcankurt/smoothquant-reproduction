"""Paper Fig. 4 analogue: |activation| and |weight| per channel of one linear
layer, before and after SmoothQuant smoothing (AI-generated script).

Captures the input X of layer L's q_proj/k_proj/v_proj (OPT: self_attn.k_proj)
on a short Pile calibration text, applies the authors' smooth_lm with the
given alpha, captures again, and plots 3D-style surfaces as in the paper
(tokens x channels -> |value|) plus per-channel max curves.  Also dumps
summary stats (max/median channel ratio, per-tensor INT8 quantization MSE)
as JSON for the slides.
"""
import argparse, json, os
import torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download
from datasets import load_dataset
from smoothquant.smooth import smooth_lm

p = argparse.ArgumentParser()
p.add_argument("--model", default="facebook/opt-6.7b")
p.add_argument("--scales", default="opt-6.7b.pt")
p.add_argument("--layer", type=int, default=20)
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--pile", default="/content/smoothquant/dataset/val.jsonl.zst")
p.add_argument("--outdir", default="/content/work/results/figures")
p.add_argument("--no_plot", action="store_true", help="only dump the JSON stats")
args = p.parse_args()
os.makedirs(args.outdir, exist_ok=True)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="cuda").eval()
text = load_dataset("json", data_files=args.pile, split="train[:200]").shuffle(seed=0)[0]["text"]
ids = tok(text, return_tensors="pt", max_length=256, truncation=True).input_ids.cuda()

layer = (model.model.decoder.layers if hasattr(model.model, "decoder") else model.model.layers)[args.layer]
lin = layer.self_attn.k_proj
cap = {}
h = lin.register_forward_hook(lambda m, x, y: cap.__setitem__("x", x[0][0].detach().float().cpu()))


@torch.no_grad()
def snapshot():
    model(ids)
    return cap["x"].abs(), lin.weight.detach().float().cpu().abs()


def int8_mse(t):  # per-tensor symmetric absmax INT8 fake-quant error
    s = t.abs().max() / 127
    return ((t / s).round() * s - t).pow(2).mean().item()


def stats(x, w):
    cmax = x.max(0).values
    return dict(act_max=cmax.max().item(), act_channel_max_over_median=(cmax.max() / cmax.median()).item(),
                w_max=w.max().item(), w_channel_max_over_median=(w.max(0).values.max() / w.max(0).values.median()).item(),
                act_int8_mse=int8_mse(x), w_int8_mse=int8_mse(w))


x0, w0 = snapshot()
smooth_lm(model, torch.load(hf_hub_download("mit-han-lab/smoothquant-scales", args.scales)), args.alpha)
x1, w1 = snapshot()
h.remove()

out = dict(model=args.model, layer=args.layer, alpha=args.alpha, tokens=ids.size(1), before=stats(x0, w0), after=stats(x1, w1))
print(json.dumps(out, indent=1))
tag = f"{args.model.split('/')[-1]}_L{args.layer}_a{args.alpha}"
json.dump(out, open(f"{args.outdir}/outliers_{tag}.json", "w"), indent=1)

if args.no_plot:
    raise SystemExit


def pool(t, rmax=256, cmax=512):
    """Max-pool rows/channels down to at most rmax x cmax for rendering.
    Max (not stride) pooling keeps every outlier visible; a full 4096x4096
    surface would take matplotlib ~20 min to render."""
    rs, cs = -(-t.size(0) // rmax), -(-t.size(1) // cmax)
    t = torch.nn.functional.pad(t, (0, (-t.size(1)) % cs, 0, (-t.size(0)) % rs))
    return t.view(t.size(0) // rs, rs, t.size(1) // cs, cs).amax((1, 3)), rs, cs


fig = plt.figure(figsize=(16, 9))
panels = [(x0, "Activation (original)"), (w0, "Weight (original)"), (x1, "Activation (SmoothQuant)"), (w1, "Weight (SmoothQuant)")]
for k, (t, title) in enumerate(panels):
    ax = fig.add_subplot(2, 2, k + 1, projection="3d")
    t, rs, cs = pool(t)
    T, C = torch.meshgrid(torch.arange(t.size(0)) * rs, torch.arange(t.size(1)) * cs, indexing="ij")
    ax.plot_surface(C.numpy(), T.numpy(), t.numpy(), cmap="coolwarm", linewidth=0, antialiased=False, rcount=t.size(0), ccount=t.size(1))
    ax.set_title(title); ax.set_xlabel("channel"); ax.set_ylabel("token" if "Act" in title else "out row"); ax.set_zlabel("|value|")
fig.suptitle(f"{args.model} layer {args.layer} k_proj input, alpha={args.alpha}")
fig.tight_layout(); fig.savefig(f"{args.outdir}/outliers3d_{tag}.png", dpi=130)

fig, axs = plt.subplots(1, 2, figsize=(14, 4))
axs[0].plot(x0.max(0).values, lw=.7, label="original"); axs[0].plot(x1.max(0).values, lw=.7, label="smoothed")
axs[0].set_title("per-channel max |X|"); axs[0].set_xlabel("input channel"); axs[0].legend(); axs[0].set_yscale("log")
axs[1].plot(w0.max(0).values, lw=.7, label="original"); axs[1].plot(w1.max(0).values, lw=.7, label="smoothed")
axs[1].set_title("per-input-channel max |W|"); axs[1].set_xlabel("input channel"); axs[1].legend(); axs[1].set_yscale("log")
fig.tight_layout(); fig.savefig(f"{args.outdir}/outliers_channelmax_{tag}.png", dpi=130)
print("saved", tag)
