"""Generate text with the tiny English GRU language model.

Usage: python3 generate.py --prompt "The music" --length 100

--device auto (default) uses a single NVIDIA GPU via PyTorch/CUDA when
present and the original numpy CPU path otherwise; --device cuda
requires CUDA; --device cpu forces numpy. Note the sampled text for a
given --seed differs between the numpy and PyTorch RNG streams.
Author: Takeo Yamamoto (GitHub: Takeo140)
License: Apache-2.0
"""
import argparse

from model import TinyGRULM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The music")
    ap.add_argument("--length", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--weights", default="weights.npz")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto: CUDA if present, else numpy CPU; "
                         "cpu: original numpy path; cuda: require NVIDIA GPU")
    args = ap.parse_args()
    use_cuda = args.device == "cuda"
    if args.device == "auto":
        try:
            from device import cuda_available
            use_cuda = cuda_available()
        except ImportError:
            use_cuda = False
    if use_cuda:
        # PyTorch path (single GPU, FP32), imported lazily.
        from device import select_device
        from model_torch import TorchTinyGRULM
        model = TorchTinyGRULM.load(args.weights,
                                    device=select_device(args.device))
    else:
        model = TinyGRULM.load(args.weights)
    print(model.generate(args.prompt, args.length, args.temperature, args.seed))


if __name__ == "__main__":
    main()
