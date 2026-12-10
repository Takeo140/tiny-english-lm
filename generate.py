"""Generate text with the tiny English GRU language model.

Usage: python3 generate.py --prompt "The music" --length 100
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
    args = ap.parse_args()
    model = TinyGRULM.load(args.weights)
    print(model.generate(args.prompt, args.length, args.temperature, args.seed))


if __name__ == "__main__":
    main()
