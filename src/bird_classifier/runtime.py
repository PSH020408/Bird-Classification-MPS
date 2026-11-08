"""Shared local execution, reproducibility and output helpers. PARK, SEHO."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch


def positive_int(value):
    """Reject zero/negative run sizes before constructing a loader or model."""
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def positive_float(value):
    """A learning rate must be finite and strictly positive."""
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number")
    return value


def runtime_args(parser, output):
    """Use the same device, seed and output flags in every local experiment."""
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(output))


def setup(device_name="auto", seed=42):
    """Seed each RNG and select a real backend; explicit MPS never silently falls back."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device_name == "auto":
        device_name = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Use --device cpu or an MPS-enabled PyTorch build.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(device_name)
    print(f"Device: {device}; seed: {seed}")
    return device


def environment(device):
    """Record installed versions instead of hard-coding the machine's advertised hardware."""
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "device": str(device),
        "machine": platform.machine(),
        "mps_available": torch.backends.mps.is_available(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torchvision", "timm", "numpy", "scikit-learn", "pillow")
        },
    }


def write_json(path, value):
    """Keep new run metrics in their own directory, separate from historical evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_checkpoint(path, value):
    """Replace a checkpoint atomically so an interrupted write keeps the old file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def file_hash(path):
    """Hash large images or checkpoints incrementally without loading them into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng(generator):
    """Include augmentation, shuffle and accelerator RNGs in epoch-boundary checkpoints."""
    np_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "numpy": [
            np_state[0],
            torch.tensor(np_state[1].astype(np.int64)),
            np_state[2],
            np_state[3],
            np_state[4],
        ],
        "loader": generator.get_state(),
    }
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state, generator):
    """Restore generator states on their required devices after loading model/optimizer state."""
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    ns = state["numpy"]
    np.random.set_state((ns[0], ns[1].cpu().numpy().astype(np.uint32), *ns[2:]))
    generator.set_state(state["loader"].cpu())
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def seed_worker(worker_id):
    # DataLoader supplies a distinct PyTorch seed to each spawned Mac worker.
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
