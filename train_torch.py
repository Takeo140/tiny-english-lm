"""PyTorch training loop for the tiny English GRU LM (CPU / single CUDA GPU).

Mirrors train.py: same batch sampling (numpy RNG seeded 0, 10 batches
per epoch), Adam, gradient clipping at 5.0, mean cross-entropy loss.
Differences: FP32 tensors on the selected device, and weights are
saved as FP32 .npz (the documented format, loadable by model.py).

Author: Takeo Yamamoto (GitHub: Takeo140)
License: Apache-2.0
"""
import numpy as np
import torch
from torch.nn import functional as F

from device import describe_device
from model_torch import TorchTinyGRULM


def train_step(model, optimizer, xs, ys):
    """One optimizer step on numpy int arrays xs, ys of shape (batch, T).
    Returns the mean loss as a float."""
    device = model.device
    xs_t = torch.as_tensor(xs, dtype=torch.long, device=device)
    ys_t = torch.as_tensor(ys, dtype=torch.long, device=device)
    logits = model(xs_t)
    loss = F.cross_entropy(logits.reshape(-1, model.vocab_size),
                           ys_t.reshape(-1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()
    return float(loss.item())


def train_torch(numpy_model, text, device, epochs=120, lr=0.005,
                seq_len=64, batch=32):
    """Train from a numpy TinyGRULM (fresh or fine-tune init, vocabulary
    already expanded) on ``text``. Returns the trained TorchTinyGRULM."""
    model = TorchTinyGRULM.from_numpy(numpy_model, device=device)
    model.train()
    print(f"device={describe_device(device)} dtype=float32 "
          f"params={model.param_count()}")
    data = np.array([model.stoi[c] for c in text], dtype=np.int64)
    if len(data) <= seq_len + 1:  # tiny data: repeat so batches can be drawn
        reps = (seq_len + 2) // max(len(data), 1) + 1
        data = np.tile(data, reps)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(0)
    T, B = seq_len, batch
    epoch_loss, nb = float("nan"), 0
    for epoch in range(1, epochs + 1):
        starts = rng.integers(0, len(data) - T - 1, size=B * 10)
        epoch_loss, nb = 0.0, 0
        for i in range(0, len(starts), B):
            batch_starts = starts[i:i + B]
            xs = np.stack([data[s:s + T] for s in batch_starts])
            ys = np.stack([data[s + 1:s + T + 1] for s in batch_starts])
            epoch_loss += train_step(model, optimizer, xs, ys)
            nb += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:4d} loss {epoch_loss / nb:.4f}", flush=True)

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        print(f"peak GPU memory allocated: {peak:.3f} GiB")
    print(f"final loss {epoch_loss / nb:.4f}")
    return model
