"""INT8 vs FP16 GEMM micro-benchmark on the shapes of a W8A8 linear layer
(AI-generated; replaces the authors' torch-int/CUTLASS kernels, which no
longer build on CUDA 12/13).

For each (M tokens, K in, N out) shape from OPT-6.7B / OPT-13B / Llama-2-7B
linear layers we time:
  fp16   : X_fp16 @ W_fp16^T                          (cuBLAS FP16 tensor cores)
  int8   : torch._int_mm(X_int8, W_int8^T) -> int32   (cuBLAS INT8 tensor cores)
           W stored (N, K) row-major and passed as W.t()  ("TN" layout, the
           layout cuBLASLt's fast IMMA kernels expect, like nn.Linear weights)
  int8_nn: same GEMM but W^T materialized (K, N) row-major ("NN" layout);
           kept to show how much the operand layout matters
  int8+dq: int8 GEMM + per-token x per-channel dequant to fp16 (what a real
           W8A8Linear must do; quantizing X adds more on top, reported too)
Reports median latency, TFLOP/s / TOP/s and speedup.  Weight memory: 2x less.
"""
import argparse, json, torch

p = argparse.ArgumentParser()
p.add_argument("--out", default="/content/work/results/gemm_bench.jsonl")
p.add_argument("--iters", type=int, default=50)
args = p.parse_args()

SHAPES = {  # name: (K, N)
    "opt-6.7b qkv/out (4096x4096)": (4096, 4096),
    "opt-6.7b fc1 (4096->16384)": (4096, 16384),
    "opt-6.7b fc2 (16384->4096)": (16384, 4096),
    "opt-13b fc1 (5120->20480)": (5120, 20480),
    "llama-2-7b up/gate (4096->11008)": (4096, 11008),
}
MS = [32, 128, 512, 2048, 8192]  # tokens in flight (decode batch .. prefill)


def bench(fn):
    for _ in range(5): fn()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True); ts = []
    for _ in range(args.iters):
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return sorted(ts)[len(ts) // 2]


dev = "cuda"; gpu = torch.cuda.get_device_name(0)
with open(args.out, "a") as f:
    for name, (K, N) in SHAPES.items():
        w16 = torch.randn(N, K, device=dev, dtype=torch.float16)
        w8 = torch.randint(-127, 128, (N, K), device=dev, dtype=torch.int8)  # nn.Linear layout (out, in)
        w8t = w8.t()                    # (K, N) view, column-major -> TN GEMM
        w8nn = w8.t().contiguous()      # (K, N) row-major          -> NN GEMM
        ws = torch.rand(1, N, device=dev, dtype=torch.float16)
        for M in MS:
            x16 = torch.randn(M, K, device=dev, dtype=torch.float16)
            x8 = torch.randint(-127, 128, (M, K), device=dev, dtype=torch.int8)
            xs = torch.rand(M, 1, device=dev, dtype=torch.float16)
            t16 = bench(lambda: x16 @ w16.t())
            t8 = bench(lambda: torch._int_mm(x8, w8t))
            t8nn = bench(lambda: torch._int_mm(x8, w8nn))
            t8dq = bench(lambda: (torch._int_mm(x8, w8t).to(torch.float16) * xs * ws))

            def full():  # dynamic per-token quant of X + int8 gemm + dequant
                s = x16.abs().amax(-1, keepdim=True).clamp(min=1e-5) / 127
                q = (x16 / s).round().clamp(-127, 127).to(torch.int8)
                return torch._int_mm(q, w8t).to(torch.float16) * s * ws
            tfull = bench(full)
            flop = 2 * M * K * N
            rec = dict(gpu=gpu, layer=name, M=M, K=K, N=N, fp16_ms=round(t16, 4), int8_ms=round(t8, 4), int8_nn_ms=round(t8nn, 4),
                       int8_dq_ms=round(t8dq, 4), int8_full_ms=round(tfull, 4),
                       fp16_tflops=round(flop / t16 / 1e9, 1), int8_tops=round(flop / t8 / 1e9, 1),
                       speedup_gemm=round(t16 / t8, 2), speedup_gemm_nn=round(t16 / t8nn, 2), speedup_dq=round(t16 / t8dq, 2), speedup_full=round(t16 / tfull, 2))
            print(json.dumps(rec), flush=True); f.write(json.dumps(rec) + "\n")
