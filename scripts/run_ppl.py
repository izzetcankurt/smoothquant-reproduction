"""WikiText-2 perplexity: FP16 vs naive W8A8 vs SmoothQuant W8A8.

Faithful port of the authors' smoothquant/ppl_eval.py (commit c61476d):
same evaluator (2048-token chunks, full test set), same quantization config
(per-channel weights, per-token dynamic activations, quantize_bmm_input=True),
bf16 base model.  Changes (AI-assisted, see README):
  * dataset id "wikitext" -> "Salesforce/wikitext" (HF Hub now needs namespace/name)
  * several configs in one process, results appended as JSON lines
  * act scales pulled from HF repo mit-han-lab/smoothquant-scales or a local .pt
  * `dtype=` instead of the deprecated `torch_dtype=`
"""
import argparse, json, os, time, gc
import torch, torch.nn as nn, tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download
from smoothquant.smooth import smooth_lm
from smoothquant.fake_quant import quantize_model

p = argparse.ArgumentParser()
p.add_argument("--model_path", required=True)
p.add_argument("--act_scales", required=True, help="HF file name in mit-han-lab/smoothquant-scales or local .pt path")
p.add_argument("--configs", default="fp16,naive,sq", help="comma list of fp16|naive|sq")
p.add_argument("--alphas", default="0.85", help="comma list, used for sq")
p.add_argument("--weight_quant", default="per_channel")
p.add_argument("--act_quant", default="per_token")
p.add_argument("--n_samples", type=int, default=None)
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--out", required=True)
args = p.parse_args()

SEQ = 2048
tok = AutoTokenizer.from_pretrained(args.model_path)
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = tok(text, return_tensors="pt").input_ids.cuda()
n = args.n_samples or ids.size(1) // SEQ


@torch.no_grad()
def evaluate(model):
    model.eval(); nlls = []
    for i in tqdm.tqdm(range(n), desc="eval", mininterval=30):
        batch = ids[:, i * SEQ:(i + 1) * SEQ].to(model.device)
        logits = model(batch).logits[:, :-1, :].float()
        loss = nn.CrossEntropyLoss()(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
        nlls.append(loss.float() * SEQ)
    return torch.exp(torch.stack(nlls).sum() / (n * SEQ)).item()


def load():
    return AutoModelForCausalLM.from_pretrained(args.model_path, dtype=getattr(torch, args.dtype), device_map="cuda")


def scales():
    path = args.act_scales if os.path.exists(args.act_scales) else hf_hub_download("mit-han-lab/smoothquant-scales", args.act_scales)
    return torch.load(path)


runs = []
for c in args.configs.split(","):
    if c == "sq":
        runs += [("sq", float(a)) for a in args.alphas.split(",")]
    else:
        runs.append((c, None))

for cfg, alpha in runs:
    t0 = time.time()
    model = load()
    if cfg == "sq":
        smooth_lm(model, scales(), alpha)
    if cfg in ("naive", "sq"):
        model = quantize_model(model, weight_quant=args.weight_quant, act_quant=args.act_quant, quantize_bmm_input=True)
    ppl = evaluate(model)
    rec = dict(model=args.model_path, config=cfg, alpha=alpha, weight_quant=args.weight_quant if cfg != "fp16" else None,
               act_quant=args.act_quant if cfg != "fp16" else None, ppl=round(ppl, 4), n_chunks=n, seq_len=SEQ,
               dtype=args.dtype, gpu=torch.cuda.get_device_name(0), seconds=round(time.time() - t0, 1),
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    print(json.dumps(rec), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    del model; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print("DONE", flush=True)
