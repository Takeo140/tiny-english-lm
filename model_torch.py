"""PyTorch version of the tiny English GRU language model (CPU / CUDA).

This mirrors ``model.py`` exactly -- same stacked-GRU equations, same
parameter names, same ``.npz`` weight format -- so existing weights
(``weights.npz``, ``weights-v2.npz``) load unchanged and weights saved
here load back into the numpy model.  The only differences are the
backend (PyTorch tensors, so a single NVIDIA GPU can be used via CUDA)
and precision: this path is FP32 throughout, while the numpy seed
weights are float64 (v2 weights are already float32).

GRU update per layer (identical to model.py):
    z = sigmoid(x @ Wz + h @ Uz + bz)
    r = sigmoid(x @ Wr + h @ Ur + br)
    n = tanh(x @ Wn + (r * h) @ Un + bn)
    h' = (1 - z) * n + z * h

Author: Takeo Yamamoto (GitHub: Takeo140)
License: Apache-2.0
"""
import json

import numpy as np
import torch
from torch import nn

from model import TinyGRULM


class TorchTinyGRULM(nn.Module):
    """Character-level stacked-GRU language model in PyTorch (FP32)."""

    def __init__(self, vocab, config):
        super().__init__()
        self.vocab = list(vocab)
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(self.vocab)
        self.config = dict(config)
        E = self.config["embed_dim"]
        H = self.config["hidden_dim"]
        L = self.config["num_layers"]
        # Parameters keep the numpy names (emb, L{i}_Wz, ..., Wo, bo) so
        # the .npz format round-trips key for key.
        self.params = nn.ParameterDict()
        self.params["emb"] = nn.Parameter(torch.empty(self.vocab_size, E))
        for layer in range(L):
            in_dim = E if layer == 0 else H
            pre = f"L{layer}_"
            for gate in ("z", "r", "n"):
                self.params[pre + "W" + gate] = nn.Parameter(torch.empty(in_dim, H))
                self.params[pre + "U" + gate] = nn.Parameter(torch.empty(H, H))
                self.params[pre + "b" + gate] = nn.Parameter(torch.zeros(H))
        self.params["Wo"] = nn.Parameter(torch.empty(H, self.vocab_size))
        self.params["bo"] = nn.Parameter(torch.zeros(self.vocab_size))
        # FP32 baseline: make the dtype explicit rather than relying on
        # the ambient default.
        self.to(torch.float32)

    # -- construction / conversion -------------------------------------
    @classmethod
    def from_numpy(cls, model, device="cpu"):
        """Build from a numpy TinyGRULM, casting weights to FP32."""
        torch_model = cls(model.vocab, model.config)
        with torch.no_grad():
            for key, param in torch_model.params.items():
                param.copy_(torch.from_numpy(
                    np.ascontiguousarray(model.params[key], dtype=np.float32)))
        return torch_model.to(device)

    @classmethod
    def load(cls, path, device="cpu"):
        """Load a .npz weights file (same format as model.py)."""
        return cls.from_numpy(TinyGRULM.load(path), device=device)

    def to_numpy(self):
        """Return an equivalent numpy TinyGRULM (FP32 weights)."""
        model = TinyGRULM(self.vocab, self.config)
        for key in model.params:
            model.params[key] = (self.params[key].detach()
                                 .cpu().numpy().astype(np.float32))
        return model

    def save(self, path):
        """Save in the documented .npz format (FP32), loadable by model.py."""
        arrays = {k: v.detach().cpu().numpy().astype(np.float32)
                  for k, v in self.params.items()}
        np.savez(path, vocab=np.array(self.vocab),
                 config=np.array(json.dumps(self.config)), **arrays)

    def param_count(self):
        return int(sum(p.numel() for p in self.parameters()))

    @property
    def device(self):
        return self.params["emb"].device

    # -- forward --------------------------------------------------------
    def initial_state(self, batch=1):
        H = self.config["hidden_dim"]
        return [torch.zeros(batch, H, dtype=torch.float32, device=self.device)
                for _ in range(self.config["num_layers"])]

    def step(self, x_idx, hs):
        """One step. x_idx: (batch,) long tensor on the model device,
        hs: list of (batch, H) per layer. Returns (logits, new hs)."""
        p = self.params
        x = p["emb"][x_idx]
        new_hs = []
        for layer in range(self.config["num_layers"]):
            h = hs[layer]
            pre = f"L{layer}_"
            z = torch.sigmoid(x @ p[pre + "Wz"] + h @ p[pre + "Uz"] + p[pre + "bz"])
            r = torch.sigmoid(x @ p[pre + "Wr"] + h @ p[pre + "Ur"] + p[pre + "br"])
            n = torch.tanh(x @ p[pre + "Wn"] + (r * h) @ p[pre + "Un"] + p[pre + "bn"])
            h_new = (1.0 - z) * n + z * h
            new_hs.append(h_new)
            x = h_new
        logits = x @ p["Wo"] + p["bo"]
        return logits, new_hs

    def forward(self, xs):
        """xs: (batch, T) long tensor. Returns logits (batch, T, vocab)."""
        hs = self.initial_state(xs.shape[0])
        outputs = []
        for t in range(xs.shape[1]):
            logits, hs = self.step(xs[:, t], hs)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    # -- generation -----------------------------------------------------
    @torch.no_grad()
    def generate(self, prompt, length=100, temperature=0.8, seed=None):
        """Sample text. Note: the RNG stream differs from the numpy
        version, so the same seed does not reproduce the same sampled
        text; the underlying logits agree to FP32 precision (see
        tests/test_device.py)."""
        self.eval()
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)
        hs = self.initial_state(1)
        out = []
        logits = None
        for ch in prompt:
            idx = self.stoi.get(ch, 0)
            logits, hs = self.step(
                torch.tensor([idx], dtype=torch.long, device=self.device), hs)
            out.append(ch)
        if logits is None:
            logits, hs = self.step(
                torch.zeros(1, dtype=torch.long, device=self.device), hs)
        for _ in range(length):
            probs = torch.softmax(logits[0] / max(temperature, 1e-6), dim=-1)
            idx = int(torch.multinomial(probs, 1, generator=generator).item())
            out.append(self.itos[idx])
            logits, hs = self.step(
                torch.tensor([idx], dtype=torch.long, device=self.device), hs)
        return "".join(out)
