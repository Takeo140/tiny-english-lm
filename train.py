"""Train / fine-tune the tiny English GRU language model (numpy only).

Train from scratch on your own text:
    python3 train.py --data mytext.txt --out weights.npz

Make the model bigger:
    python3 train.py --data mytext.txt --hidden 256 --layers 2 --embed 128

Fine-tune existing weights on new text (vocabulary grows automatically):
    python3 train.py --data mytext.txt --init weights.npz --out weights2.npz

GPU (single NVIDIA GPU, PyTorch/CUDA, FP32): --device auto uses CUDA
when present and falls back to the original numpy CPU path otherwise;
--device cuda requires CUDA; --device cpu forces the numpy path.
    python3 train.py --data mytext.txt --init weights-v2.npz --device auto

Author: Takeo Yamamoto (GitHub: Takeo140)
License: Apache-2.0
"""
import argparse

import numpy as np

from model import TinyGRULM


def _cuda_available():
    try:
        from device import cuda_available
    except ImportError:
        return False
    return cuda_available()


def forward_backward(model, xs, ys):
    """xs, ys: (batch, T) int arrays. Returns mean loss and grads."""
    p = model.params
    B, T = xs.shape
    L = model.config["num_layers"]
    hs = model.initial_state(B)
    caches = []
    probs_list = []
    loss = 0.0
    for t in range(T):
        logits, hs, cache = model.step(xs[:, t], hs)
        caches.append(cache)
        m = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - m)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs_list.append(probs)
        loss -= np.log(probs[np.arange(B), ys[:, t]] + 1e-12).sum()
    loss /= (B * T)

    grads = {k: np.zeros_like(v) for k, v in p.items()}
    dh_next = [np.zeros_like(h) for h in hs]
    for t in reversed(range(T)):
        x_idx, layer_caches, top_h = caches[t]
        dlogits = probs_list[t].copy()
        dlogits[np.arange(B), ys[:, t]] -= 1.0
        dlogits /= (B * T)
        grads["Wo"] += top_h.T @ dlogits
        grads["bo"] += dlogits.sum(axis=0)
        dx = dlogits @ p["Wo"].T  # gradient into top layer output

        for layer in reversed(range(L)):
            x, h_prev, z, r, n, h_new = layer_caches[layer]
            pre = f"L{layer}_"
            dh = dx + dh_next[layer]

            dn = dh * (1.0 - z)
            dz = dh * (h_prev - n)
            dh_prev = dh * z

            dn_raw = dn * (1.0 - n ** 2)
            grads[pre + "Wn"] += x.T @ dn_raw
            grads[pre + "bn"] += dn_raw.sum(axis=0)
            d_rh = dn_raw @ p[pre + "Un"].T
            grads[pre + "Un"] += (r * h_prev).T @ dn_raw
            dr = d_rh * h_prev
            dh_prev = dh_prev + d_rh * r
            dx_new = dn_raw @ p[pre + "Wn"].T

            dr_raw = dr * r * (1.0 - r)
            grads[pre + "Wr"] += x.T @ dr_raw
            grads[pre + "Ur"] += h_prev.T @ dr_raw
            grads[pre + "br"] += dr_raw.sum(axis=0)
            dh_prev = dh_prev + dr_raw @ p[pre + "Ur"].T
            dx_new = dx_new + dr_raw @ p[pre + "Wr"].T

            dz_raw = dz * z * (1.0 - z)
            grads[pre + "Wz"] += x.T @ dz_raw
            grads[pre + "Uz"] += h_prev.T @ dz_raw
            grads[pre + "bz"] += dz_raw.sum(axis=0)
            dh_prev = dh_prev + dz_raw @ p[pre + "Uz"].T
            dx_new = dx_new + dz_raw @ p[pre + "Wz"].T

            dh_next[layer] = dh_prev
            dx = dx_new

        np.add.at(grads["emb"], x_idx, dx)
    return loss, grads


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="corpus.txt", help="training text file (UTF-8)")
    ap.add_argument("--init", default=None, help="existing weights.npz to fine-tune from")
    ap.add_argument("--out", default="weights.npz", help="output weights file")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--embed", type=int, default=64, help="embedding dim (from scratch only)")
    ap.add_argument("--hidden", type=int, default=128, help="hidden dim (from scratch only)")
    ap.add_argument("--layers", type=int, default=1, help="GRU layers (from scratch only)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto: CUDA if present, else numpy CPU; "
                         "cpu: original numpy path; cuda: require NVIDIA GPU")
    args = ap.parse_args()

    text = open(args.data, encoding="utf-8").read()
    if args.init:
        model = TinyGRULM.load(args.init)
        before = model.vocab_size
        model.expand_vocab(sorted(set(text)))
        print(f"fine-tune from {args.init}: vocab {before} -> {model.vocab_size}")
    else:
        vocab = sorted(set(text))
        config = {"embed_dim": args.embed, "hidden_dim": args.hidden,
                  "num_layers": args.layers}
        model = TinyGRULM(vocab, config)
    print(f"data={args.data} chars={len(text)} vocab={model.vocab_size} "
          f"config={model.config} params={model.param_count()}")
    if args.device == "cuda" or (args.device == "auto" and _cuda_available()):
        # PyTorch path (single GPU, FP32). Imported lazily so the numpy
        # CPU path never requires PyTorch.
        from device import select_device
        from train_torch import train_torch
        trained = train_torch(model, text, select_device(args.device),
                              epochs=args.epochs, lr=args.lr,
                              seq_len=args.seq_len, batch=args.batch)
        trained.save(args.out)
        print(f"saved {args.out}")
        return
    data = np.array([model.stoi[c] for c in text], dtype=np.int64)
    if len(data) <= args.seq_len + 1:  # tiny data: repeat so batches can be drawn
        reps = (args.seq_len + 2) // max(len(data), 1) + 1
        data = np.tile(data, reps)

    m_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    step = 0
    rng = np.random.default_rng(0)
    T, B = args.seq_len, args.batch
    epoch_loss = float("nan")
    for epoch in range(1, args.epochs + 1):
        starts = rng.integers(0, len(data) - T - 1, size=B * 10)
        epoch_loss, nb = 0.0, 0
        for i in range(0, len(starts), B):
            batch_starts = starts[i:i + B]
            xs = np.stack([data[s:s + T] for s in batch_starts])
            ys = np.stack([data[s + 1:s + T + 1] for s in batch_starts])
            loss, grads = forward_backward(model, xs, ys)
            norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
            if norm > 5.0:
                for k in grads:
                    grads[k] *= 5.0 / norm
            step += 1
            for k in model.params:
                m_adam[k] = 0.9 * m_adam[k] + 0.1 * grads[k]
                v_adam[k] = 0.999 * v_adam[k] + 0.001 * grads[k] ** 2
                m_hat = m_adam[k] / (1 - 0.9 ** step)
                v_hat = v_adam[k] / (1 - 0.999 ** step)
                model.params[k] -= args.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            epoch_loss += loss
            nb += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:4d} loss {epoch_loss / nb:.4f}", flush=True)

    model.save(args.out)
    print(f"saved {args.out} final loss {epoch_loss / nb:.4f}")


if __name__ == "__main__":
    main()
