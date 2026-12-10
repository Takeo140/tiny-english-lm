"""Tiny English character-level language model (stacked GRU, numpy only).

The model size is controlled by a config dict:
    {"embed_dim": 64, "hidden_dim": 128, "num_layers": 1}
Increase hidden_dim / num_layers and retrain to scale the model up.

Author: Takeo Yamamoto (GitHub: Takeo140)
License: Apache-2.0
"""
import json

import numpy as np

DEFAULT_CONFIG = {"embed_dim": 64, "hidden_dim": 128, "num_layers": 1}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class TinyGRULM:
    """Character-level stacked-GRU language model in pure numpy."""

    def __init__(self, vocab, config=None, seed=42):
        self.config = dict(DEFAULT_CONFIG)
        if config:
            self.config.update(config)
        self.vocab = list(vocab)
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(self.vocab)
        E = self.config["embed_dim"]
        H = self.config["hidden_dim"]
        L = self.config["num_layers"]
        rng = np.random.default_rng(seed)
        scale = lambda fan_in: np.sqrt(1.0 / fan_in)
        self.params = {"emb": rng.normal(0, 0.1, (self.vocab_size, E))}
        for layer in range(L):
            in_dim = E if layer == 0 else H
            pre = f"L{layer}_"
            for gate in ("z", "r", "n"):
                self.params[pre + "W" + gate] = rng.normal(0, scale(in_dim), (in_dim, H))
                self.params[pre + "U" + gate] = rng.normal(0, scale(H), (H, H))
                self.params[pre + "b" + gate] = np.zeros(H)
        self.params["Wo"] = rng.normal(0, scale(H), (H, self.vocab_size))
        self.params["bo"] = np.zeros(self.vocab_size)

    def param_count(self):
        return int(sum(p.size for p in self.params.values()))

    def _gru_layer(self, layer, x, h):
        p = self.params
        pre = f"L{layer}_"
        z = sigmoid(x @ p[pre + "Wz"] + h @ p[pre + "Uz"] + p[pre + "bz"])
        r = sigmoid(x @ p[pre + "Wr"] + h @ p[pre + "Ur"] + p[pre + "br"])
        n = np.tanh(x @ p[pre + "Wn"] + (r * h) @ p[pre + "Un"] + p[pre + "bn"])
        h_new = (1.0 - z) * n + z * h
        return h_new, (x, h, z, r, n, h_new)

    def step(self, x_idx, hs):
        """One step. x_idx: (batch,) int, hs: list of (batch, H) per layer.
        Returns logits, new hs, caches."""
        p = self.params
        x = p["emb"][x_idx]
        caches = []
        new_hs = []
        for layer in range(self.config["num_layers"]):
            h_new, cache = self._gru_layer(layer, x, hs[layer])
            caches.append(cache)
            new_hs.append(h_new)
            x = h_new
        logits = x @ p["Wo"] + p["bo"]
        return logits, new_hs, (x_idx, caches, x)

    def initial_state(self, batch=1):
        H = self.config["hidden_dim"]
        return [np.zeros((batch, H)) for _ in range(self.config["num_layers"])]

    def save(self, path):
        np.savez(path, vocab=np.array(self.vocab),
                 config=np.array(json.dumps(self.config)),
                 **self.params)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        vocab = [str(c) for c in data["vocab"]]
        config = json.loads(str(data["config"]))
        model = cls(vocab, config)
        for k in model.params:
            model.params[k] = data[k]
        return model

    def expand_vocab(self, new_chars, seed=1):
        """Grow the vocabulary (for fine-tuning on new text). Existing
        weights are kept; new rows/columns are randomly initialized."""
        new_chars = [c for c in new_chars if c not in self.stoi]
        if not new_chars:
            return
        rng = np.random.default_rng(seed)
        E = self.config["embed_dim"]
        H = self.config["hidden_dim"]
        self.params["emb"] = np.vstack(
            [self.params["emb"], rng.normal(0, 0.1, (len(new_chars), E))])
        self.params["Wo"] = np.hstack(
            [self.params["Wo"], rng.normal(0, np.sqrt(1.0 / H), (H, len(new_chars)))])
        self.params["bo"] = np.concatenate(
            [self.params["bo"], np.zeros(len(new_chars))])
        self.vocab = self.vocab + new_chars
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(self.vocab)

    def generate(self, prompt, length=100, temperature=0.8, seed=None):
        rng = np.random.default_rng(seed)
        hs = self.initial_state(1)
        out = []
        logits = None
        for ch in prompt:
            idx = self.stoi.get(ch, 0)
            logits, hs, _ = self.step(np.array([idx]), hs)
            out.append(ch)
        if logits is None:
            logits, hs, _ = self.step(np.array([0]), hs)
        for _ in range(length):
            scaled = logits[0] / max(temperature, 1e-6)
            scaled = scaled - scaled.max()
            probs = np.exp(scaled)
            probs = probs / probs.sum()
            idx = int(rng.choice(self.vocab_size, p=probs))
            out.append(self.itos[idx])
            logits, hs, _ = self.step(np.array([idx]), hs)
        return "".join(out)
