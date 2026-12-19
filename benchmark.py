"""Per-batch training benchmark for the tiny English GRU LM.

Measures one full training step (forward + backward + Adam update,
FP32) for each requested batch size, on CPU or a single NVIDIA GPU
(CUDA), and reports GPU memory when running on CUDA.

    python3 benchmark.py                      # auto: CUDA if present
    python3 benchmark.py --device cpu
    python3 benchmark.py --device cuda --batches 32 128 512
    python3 benchmark.py --weights weights-v2.npz --seq-len 64

Timings use time.perf_counter with torch.cuda.synchronize() around
each measured step on CUDA, after warmup steps.  Synthetic random
token batches are used, so no corpus file is needed.

Author: Takeo Yamamoto (GitHub: Takeo140)
License: Apache-2.0
"""
import argparse
import time

import numpy as np
import torch

from device import describe_device, select_device
from model_torch import TorchTinyGRULM
from train_torch import train_step


def benchmark_batch(model, batch, seq_len, warmup=2, repeats=5, seed=0):
    """Time training steps at one batch size. Returns a result dict."""
    device = model.device
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    rng = np.random.default_rng(seed)
    xs = rng.integers(0, model.vocab_size, size=(batch, seq_len))
    ys = rng.integers(0, model.vocab_size, size=(batch, seq_len))

    model.train()
    for _ in range(warmup):
        train_step(model, optimizer, xs, ys)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        train_step(model, optimizer, xs, ys)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)

    result = {
        "batch": batch,
        "seq_len": seq_len,
        "ms_per_step": float(np.median(times) * 1000),
        "steps_per_sec": float(1.0 / np.median(times)),
        "tokens_per_sec": float(batch * seq_len / np.median(times)),
        "gpu_peak_allocated_gib": None,
        "gpu_peak_reserved_gib": None,
    }
    if device.type == "cuda":
        result["gpu_peak_allocated_gib"] = (
            torch.cuda.max_memory_allocated(device) / 2**30)
        result["gpu_peak_reserved_gib"] = (
            torch.cuda.max_memory_reserved(device) / 2**30)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights-v2.npz")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"],
                    default="auto")
    ap.add_argument("--batches", type=int, nargs="+",
                    default=[32, 128, 512])
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    device = select_device(args.device)
    model = TorchTinyGRULM.load(args.weights, device=device)
    print(f"weights={args.weights} config={model.config} "
          f"params={model.param_count()} dtype=float32")
    print(f"device={describe_device(device)}")
    header = (f"{'batch':>6} {'seq':>5} {'ms/step':>10} {'steps/s':>9} "
              f"{'tokens/s':>12} {'GPU peak alloc':>15} {'GPU peak reserv':>16}")
    print(header)
    for batch in args.batches:
        r = benchmark_batch(model, batch, args.seq_len,
                            warmup=args.warmup, repeats=args.repeats)
        alloc = (f"{r['gpu_peak_allocated_gib']:.3f} GiB"
                  if r["gpu_peak_allocated_gib"] is not None else "n/a (CPU)")
        reserv = (f"{r['gpu_peak_reserved_gib']:.3f} GiB"
                  if r["gpu_peak_reserved_gib"] is not None else "n/a (CPU)")
        print(f"{r['batch']:>6} {r['seq_len']:>5} {r['ms_per_step']:>10.2f} "
              f"{r['steps_per_sec']:>9.2f} {r['tokens_per_sec']:>12,.0f} "
              f"{alloc:>15} {reserv:>16}")


if __name__ == "__main__":
    main()
