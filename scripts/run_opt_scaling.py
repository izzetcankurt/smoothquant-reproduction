"""OPT scaling experiment (paper Fig. 7 / Table 4 analogue).

For each OPT size: FP16 vs naive W8A8 vs SmoothQuant W8A8 (alpha=0.5),
both quantized with the authors' OPT demo setting: per-tensor weights,
per-tensor *dynamic* activations, BMM inputs quantized (= paper Table 2
"W8A8" baseline and "SmoothQuant-O2").

Metrics
  * LAMBADA last-token accuracy on the first 1000 validation examples
    (exactly the evaluator of examples/smoothquant_opt_demo.ipynb)
  * WikiText-2 test perplexity, 2048-token chunks (evaluator of ppl_eval.py)

Act scales: authors' files from HF mit-han-lab/smoothquant-scales when they
exist (opt-1.3b and larger); otherwise generated here with the authors'
calibration.get_act_scales (Pile val, 512 samples x 512 tokens, as in the paper).

AI-assisted script (see README); evaluators/quantizers are the authors' code.
"""
import argparse, json, os, time, gc
import torch, torch.nn as nn, tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, OPTForCausalLM
from huggingface_hub import hf_hub_download, list_repo_files
from smoothquant.smooth import smooth_lm
from smoothquant.fake_quant import quantize_opt
from smoothquant.calibration import get_act_scales

p = argparse.ArgumentParser()
p.add_argument("--sizes", default="125m,350m,1.3b,2.7b,6.7b")
p.add_argument("--configs", default="fp16,naive,sq")
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--weight_quant", default="per_tensor")
p.add_argument("--act_quant", default="per_tensor")
p.add_argument("--pile", default="/content/smoothquant/dataset/val.jsonl.zst")
p.add_argument("--scales_dir", default="/content/work/act_scales")
p.add_argument("--out", required=True)
args = p.parse_args()
os.makedirs(args.scales_dir, exist_ok=True)
SEQ = 2048
HF_SCALES = set(list_repo_files("mit-han-lab/smoothquant-scales"))

wiki_text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
try:
    lambada = load_dataset("cimec/lambada", split="validation[:1000]")
except Exception:
    lambada = load_dataset("EleutherAI/lambada_openai", "default", split="test[:1000]")


@torch.no_grad()
def lambada_acc(model, tok):
    hit = 0
    for ex in lambada:
        ids = tok(ex["text"], return_tensors="pt").input_ids.cuda()
        pred = model(ids).logits[:, -2, :].argmax(-1)
        hit += int(pred.item() == ids[0, -1].item())
    return hit / len(lambada)


@torch.no_grad()
def wiki_ppl(model, ids):
    n = ids.size(1) // SEQ; nlls = []
    for i in tqdm.tqdm(range(n), desc="wiki", mininterval=30):
        b = ids[:, i * SEQ:(i + 1) * SEQ]
        logits = model(b).logits[:, :-1, :].float()
        nlls.append(nn.CrossEntropyLoss()(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1)) * SEQ)
    return torch.exp(torch.stack(nlls).sum() / (n * SEQ)).item()


def load(name):
    return OPTForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda").eval()


def get_scales(size, name, tok):
    fn = f"opt-{size}.pt"
    if fn in HF_SCALES:
        return torch.load(hf_hub_download("mit-han-lab/smoothquant-scales", fn)), "authors"
    local = os.path.join(args.scales_dir, fn)
    if not os.path.exists(local):
        m = load(name)
        torch.save(get_act_scales(m, tok, args.pile, 512, 512), local)
        del m; gc.collect(); torch.cuda.empty_cache()
    return torch.load(local), "ours(pile-val,512x512)"


for size in args.sizes.split(","):
    name = f"facebook/opt-{size}"
    tok = AutoTokenizer.from_pretrained(name)
    wiki_ids = tok(wiki_text, return_tensors="pt").input_ids.cuda()
    for cfg in args.configs.split(","):
        t0 = time.time(); src = None
        model = load(name)
        if cfg == "sq":
            sc, src = get_scales(size, name, tok)
            smooth_lm(model, sc, args.alpha)
        if cfg in ("naive", "sq"):
            model = quantize_opt(model, weight_quant=args.weight_quant, act_quant=args.act_quant, quantize_bmm_input=True)
        rec = dict(model=name, config=cfg, alpha=args.alpha if cfg == "sq" else None,
                   weight_quant=None if cfg == "fp16" else args.weight_quant,
                   act_quant=None if cfg == "fp16" else args.act_quant, scales=src,
                   lambada_acc=round(lambada_acc(model, tok), 4), wiki_ppl=round(wiki_ppl(model, wiki_ids), 3),
                   gpu=torch.cuda.get_device_name(0), seconds=round(time.time() - t0, 1))
        print(json.dumps(rec), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        del model; gc.collect(); torch.cuda.empty_cache()
print("DONE", flush=True)
