"""Device selection for the optional PyTorch (CPU / NVIDIA CUDA) path.

The original numpy implementation remains the CPU baseline and needs no
PyTorch at all.  This module is only imported when a torch path is
requested (``--device cuda``, or ``--device auto`` on a machine where
CUDA is present).

Selection rules (single GPU only, FP32 baseline):

- ``auto``: ``cuda:0`` if PyTorch reports a CUDA device, else ``cpu``.
- ``cpu``:  always CPU.
- ``cuda``: ``cuda:0``; raises a clear error if CUDA is unavailable
  instead of silently falling back.

Author: Takeo Yamamoto (GitHub: Takeo140)
License: Apache-2.0
"""


def cuda_available():
    """True if PyTorch is installed and sees an NVIDIA CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def select_device(preference="auto"):
    """Return a ``torch.device`` for ``preference`` in {auto, cpu, cuda}."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed; the GPU path needs it "
            "(see requirements-gpu.txt). The numpy CPU path "
            "(--device cpu) works without PyTorch."
        ) from exc

    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "--device cuda requested but no NVIDIA CUDA device is "
                "available (torch.cuda.is_available() is False). "
                "Install a CUDA build of PyTorch and check the driver, "
                "or use --device auto / --device cpu."
            )
        return torch.device("cuda:0")
    if preference == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"unknown device preference: {preference!r}")


def describe_device(device):
    """One-line human-readable description, e.g. for training logs."""
    import torch

    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        total_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        return f"cuda:0 ({name}, {total_gib:.1f} GiB)"
    return "cpu"
