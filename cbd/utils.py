"""Small helpers: device, seeding, JSON, finiteness checks."""
import json
import os
from pathlib import Path

import torch


def get_device(name: str = "auto") -> torch.device:
    """Pick MPS (Apple GPU), then CUDA, then CPU, unless a name is given."""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path):
    """Write JSON, creating the parent folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path):
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_torch(obj, path):
    """Atomic torch.save, so an interrupted run never leaves a broken file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_torch(path):
    """Load a checkpoint written by this project onto the CPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


def model_is_finite(model: torch.nn.Module) -> bool:
    """True if no parameter or BatchNorm buffer contains NaN or Inf."""
    tensors = [t for t in model.state_dict().values() if t.is_floating_point()]
    return bool(torch.stack([torch.isfinite(t).all() for t in tensors]).all())


def cpu_state(module: torch.nn.Module) -> dict:
    """Detached CPU copy of a state dict."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
