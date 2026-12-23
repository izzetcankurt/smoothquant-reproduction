"""SmoothQuant efficiency levels O1 / O2 / O3 on OPT (paper Table 2, Tables 3-4).

  O1: per-tensor weights, per-token  dynamic activations
  O2: per-tensor weights, per-tensor dynamic activations
  O3: per-tensor weights, per-tensor STATIC  activations  (most efficient)

The authors' public fake-quant code only has dynamic activation quantization
(O1/O2). O3 is added here: after smoothing, a fixed scale per activation
tensor is calibrated once with the authors' calibration.get_static_decoder_layer_scales
(512 Pile-val samples x 512 tokens, the paper's setting). At inference these
fixed scales are used instead of the runtime max, so values outside the
calibrated range are clipped to [-127, 127]. As in the paper's O-levels (and
quantize_opt(quantize_bmm_input=True)), the inputs of every linear layer and the
outputs of q/k/v_proj (= BMM inputs) are quantized.

Metrics and evaluators are those of run_opt_scaling.py (LAMBADA[:1000] last-token
accuracy, WikiText-2 ppl at 2048 tokens).

AI-generated script (see README). Smoothing, calibration and W8A8Linear are the authors' code;
only the static-scale wiring (quantize_opt_static) is new.
"""
import argparse, json, time, gc
from functools import partial
import torch, torch.nn as nn, tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, OPTForCausalLM
from transformers.models.opt.modeling_opt import OPTDecoderLayer
from huggingface_hub import hf_hub_download
from smoothquant.smooth import smooth_lm
from smoothquant.fake_quant import W8A8Linear, quantize_opt
from smoothquant.calibration import get_static_decoder_layer_scales

p = argparse.ArgumentParser()
p.add_argument("--sizes", default="6.7b")
p.add_argument("--levels", default="O1,O2,O3")
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--pile", default="/content/smoothquant/dataset/val.jsonl.zst")
p.add_argument("--calib_samples", type=int, default=512)
p.add_argument("--out", required=True)
args = p.parse_args()
SEQ = 2048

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
        hit += int(model(ids).logits[:, -2, :].argmax(-1).item() == ids[0, -1].item())
    return hit / len(lambada)


@torch.no_grad()
def wiki_ppl(model, ids):
    n = ids.size(1) // SEQ; nlls = []
    for i in tqdm.tqdm(range(n), desc="wiki", mininterval=30):
        b = ids[:, i * SEQ:(i + 1) * SEQ]
        logits = model(b).logits[:, :-1, :].float()
        nlls.append(nn.CrossEntropyLoss()(logits.reshape(-1, logits.size(-1)), b[:, 1:].reshape(-1)) * SEQ)
    return torch.exp(torch.stack(nlls).sum() / (n * SEQ)).item()


@torch.no_grad()
def quantize_static(t, scale):
    """Per-tensor INT8 fake quantization with a FIXED (calibrated) scale."""
    return (t / scale).round().clamp(-127, 127).mul(scale)


def static_linear(lin, in_scale, out_scale=None):
    q = W8A8Linear.from_float(lin, weight_quant="per_tensor", act_quant="per_tensor",
                              quantize_output=out_scale is not None)
    q.act_quant = partial(quantize_static, scale=in_scale)
    q.act_quant_name = "per_tensor_static"
    if out_scale is not None:
        q.output_quant = partial(quantize_static, scale=out_scale)
        q.output_quant_name = "per_tensor_static"
    return q


def quantize_opt_static(model, layer_scales):
    layers = [m for m in model.modules() if isinstance(m, OPTDecoderLayer)]
    assert len(layers) == len(layer_scales)
    for layer, s in zip(layers, layer_scales):
        at = layer.self_attn
        at.q_proj = static_linear(at.q_proj, s["attn_input_scale"], s["q_output_scale"])
        at.k_proj = static_linear(at.k_proj, s["attn_input_scale"], s["k_output_scale"])
        at.v_proj = static_linear(at.v_proj, s["attn_input_scale"], s["v_output_scale"])
        at.out_proj = static_linear(at.out_proj, s["out_input_scale"])
        layer.fc1 = static_linear(layer.fc1, s["fc1_input_scale"])
        layer.fc2 = static_linear(layer.fc2, s["fc2_input_scale"])
    return model


for size in args.sizes.split(","):
    name = f"facebook/opt-{size}"
    tok = AutoTokenizer.from_pretrained(name)
    wiki_ids = tok(wiki_text, return_tensors="pt").input_ids.cuda()
    act_scales = torch.load(hf_hub_download("mit-han-lab/smoothquant-scales", f"opt-{size}.pt"))
    for level in args.levels.split(","):
        t0 = time.time()
        model = OPTForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda").eval()
        smooth_lm(model, act_scales, args.alpha)
        if level == "O1":
            model = quantize_opt(model, weight_quant="per_tensor", act_quant="per_token", quantize_bmm_input=True)
        elif level == "O2":
            model = quantize_opt(model, weight_quant="per_tensor", act_quant="per_tensor", quantize_bmm_input=True)
        elif level == "O3":
            # static scales are calibrated on the *smoothed* FP16 model (as in the authors' export_int8_model.py)
            layer_scales, _ = get_static_decoder_layer_scales(model, tok, args.pile, args.calib_samples, 512)
            model = quantize_opt_static(model, layer_scales)
        rec = dict(model=name, config=f"SmoothQuant-{level}", alpha=args.alpha,
                   lambada_acc=round(lambada_acc(model, tok), 4), wiki_ppl=round(wiki_ppl(model, wiki_ids), 3),
                   gpu=torch.cuda.get_device_name(0), seconds=round(time.time() - t0, 1))
        print(json.dumps(rec), flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        del model; gc.collect(); torch.cuda.empty_cache()
print("DONE", flush=True)
