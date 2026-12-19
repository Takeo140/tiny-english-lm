"""Tests for the PyTorch CPU/CUDA path (device.py, model_torch.py).

Run from the repository root:
    python3 -m unittest discover -s tests -v

The CPU-vs-GPU output comparison is skipped when no NVIDIA CUDA
device is present; everything else runs on CPU with a CPU-only
PyTorch build.  License: Apache-2.0
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark import benchmark_batch  # noqa: E402
from device import cuda_available, select_device  # noqa: E402
from model import TinyGRULM  # noqa: E402
from model_torch import TorchTinyGRULM  # noqa: E402
from train_torch import train_step  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
V2 = os.path.join(ROOT, "weights-v2.npz")
SEED_WEIGHTS = os.path.join(ROOT, "weights.npz")


def numpy_logits(model, xs):
    """Logits (batch, T, vocab) from the numpy model."""
    hs = model.initial_state(xs.shape[0])
    outputs = []
    for t in range(xs.shape[1]):
        logits, hs, _ = model.step(xs[:, t], hs)
        outputs.append(logits)
    return np.stack(outputs, axis=1)


class TestDeviceSelection(unittest.TestCase):
    def test_auto_matches_cuda_presence(self):
        expected = "cuda" if cuda_available() else "cpu"
        self.assertEqual(select_device("auto").type, expected)

    def test_cpu_always_cpu(self):
        self.assertEqual(select_device("cpu").type, "cpu")

    def test_cuda_requires_device(self):
        if cuda_available():
            self.assertEqual(select_device("cuda").type, "cuda")
        else:
            with self.assertRaises(RuntimeError):
                select_device("cuda")


class TestTorchModel(unittest.TestCase):
    def setUp(self):
        self.numpy_model = TinyGRULM.load(V2)
        self.torch_model = TorchTinyGRULM.load(V2, device="cpu")
        rng = np.random.default_rng(0)
        self.xs = rng.integers(0, self.numpy_model.vocab_size, size=(4, 16))

    def test_param_count_and_fp32(self):
        self.assertEqual(self.torch_model.param_count(),
                         self.numpy_model.param_count())
        for param in self.torch_model.parameters():
            self.assertEqual(param.dtype, torch.float32)

    def test_cpu_logits_match_numpy(self):
        expected = numpy_logits(self.numpy_model, self.xs)
        with torch.no_grad():
            actual = self.torch_model(
                torch.as_tensor(self.xs, dtype=torch.long)).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    def test_seed_weights_load(self):
        # Original seed weights are float64; the torch path casts to FP32.
        model = TorchTinyGRULM.load(SEED_WEIGHTS, device="cpu")
        self.assertEqual(model.param_count(), 86271)
        self.assertTrue(all(p.dtype == torch.float32
                            for p in model.parameters()))

    def test_save_load_roundtrip_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "roundtrip.npz")
            self.torch_model.save(path)
            data = np.load(path, allow_pickle=False)
            for key in self.numpy_model.params:
                self.assertIn(key, data.files)
                self.assertEqual(data[key].dtype, np.float32)
            reloaded = TinyGRULM.load(path)  # numpy model reads it back
            self.assertEqual(reloaded.config, self.numpy_model.config)
            self.assertEqual(reloaded.vocab, self.numpy_model.vocab)
            np.testing.assert_allclose(
                numpy_logits(reloaded, self.xs),
                numpy_logits(self.numpy_model, self.xs),
                rtol=1e-4, atol=1e-4)

    def test_train_step_updates_params(self):
        model = TorchTinyGRULM.load(V2, device="cpu")
        before = model.params["Wo"].detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
        ys = np.roll(self.xs, -1, axis=1)
        loss = train_step(model, optimizer, self.xs, ys)
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, model.params["Wo"].detach()))

    def test_generate_length(self):
        text = self.torch_model.generate("The music", length=20,
                                         temperature=0.7, seed=1)
        self.assertTrue(text.startswith("The music"))
        self.assertEqual(len(text), len("The music") + 20)

    def test_benchmark_smoke_cpu(self):
        result = benchmark_batch(self.torch_model, batch=2, seq_len=8,
                                 warmup=1, repeats=2)
        self.assertGreater(result["tokens_per_sec"], 0)
        self.assertIsNone(result["gpu_peak_allocated_gib"])


@unittest.skipUnless(cuda_available(), "no NVIDIA CUDA device available")
class TestCpuGpuComparison(unittest.TestCase):
    def test_cpu_gpu_logits_match(self):
        xs = np.random.default_rng(0).integers(0, 81, size=(4, 16))
        cpu_model = TorchTinyGRULM.load(V2, device="cpu")
        gpu_model = TorchTinyGRULM.load(V2, device="cuda:0")
        with torch.no_grad():
            cpu_logits = cpu_model(torch.as_tensor(xs, dtype=torch.long))
            gpu_logits = gpu_model(
                torch.as_tensor(xs, dtype=torch.long, device="cuda:0")).cpu()
        np.testing.assert_allclose(gpu_logits.numpy(), cpu_logits.numpy(),
                                   rtol=1e-4, atol=1e-4)

    def test_gpu_train_step_and_memory(self):
        model = TorchTinyGRULM.load(V2, device="cuda:0")
        result = benchmark_batch(model, batch=8, seq_len=16,
                                 warmup=1, repeats=2)
        self.assertGreater(result["tokens_per_sec"], 0)
        self.assertGreater(result["gpu_peak_allocated_gib"], 0)


if __name__ == "__main__":
    unittest.main()
