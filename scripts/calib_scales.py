"""Generate SmoothQuant activation scales ourselves (instead of the authors' HF files).

Thin wrapper around the authors' calibration.get_act_scales, with the paper's
calibration setting: 512 random Pile-validation samples x 512 tokens.
Equivalent to upstream examples/generate_act_scales.py, but uses AutoModel
so it works for both OPT and Llama.

AI-assisted script (see README); the calibration itself is the authors' code.
"""
import argparse, os, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from smoothquant.calibration import get_act_scales

p = argparse.ArgumentParser()
p.add_argument("--model_path", required=True)
p.add_argument("--out", required=True, help="output .pt path")
p.add_argument("--pile", default="/content/smoothquant/dataset/val.jsonl.zst")
p.add_argument("--num_samples", type=int, default=512)
p.add_argument("--seq_len", type=int, default=512)
args = p.parse_args()

t0 = time.time()
tok = AutoTokenizer.from_pretrained(args.model_path)
model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.float16, device_map="cuda").eval()
scales = get_act_scales(model, tok, args.pile, args.num_samples, args.seq_len)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save(scales, args.out)
print(f"saved {len(scales)} layer scales to {args.out} in {time.time() - t0:.0f}s", flush=True)
