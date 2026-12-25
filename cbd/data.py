"""CIFAR-10 kept as uint8 tensors on the device, with batched augmentation.

There is no DataLoader: indexing, cropping and flipping run on the GPU, so no
worker processes are needed (they are slow to start on macOS). Images leave this module in the
[0, 1] pixel space; triggers are inserted afterwards and normalisation is the first layer
of the model, which gives the order required by the assignment.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import Config


@dataclass
class Data:
    """Images are uint8 (N, 3, 32, 32) on the device; index tensors are on the CPU."""

    x: torch.Tensor
    y: torch.Tensor
    y_cpu: torch.Tensor
    train_idx: torch.Tensor      # the 49,000 images available for training
    val_idx: torch.Tensor        # the 1,000 clean validation images
    x_test: torch.Tensor
    y_test: torch.Tensor

    @property
    def val(self):
        """Validation images and labels on the device."""
        i = self.val_idx.to(self.x.device)
        return self.x[i], self.y[i]


def validation_split(n: int = 50_000, n_val: int = 1_000):
    """Exact split of the assignment: randperm(50000)[:1000] after manual_seed(0)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        perm = torch.randperm(n)
    return perm[n_val:].sort().values, perm[:n_val]


def _synthetic(n, seed):
    """Easy class-dependent images, used by the tests when CIFAR-10 is not available."""
    proto = F.interpolate(torch.rand(10, 3, 4, 4, generator=torch.Generator().manual_seed(1)),
                          size=32, mode="bilinear", align_corners=False)
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.empty(n, 3, 32, 32, dtype=torch.uint8)
    for i in range(0, n, 5000):
        b = proto[y[i:i + 5000]]
        x[i:i + 5000] = ((b + 0.15 * torch.randn(b.shape, generator=g)).clamp(0, 1) * 255).byte()
    return x, y


def load_data(root, device, cfg: Config, synthetic: bool = False) -> Data:
    """Load CIFAR-10 (downloaded on first use) and apply the prescribed split."""
    if synthetic:
        (x, y), (xt, yt) = _synthetic(50_000, 2), _synthetic(10_000, 3)
    else:
        from torchvision.datasets import CIFAR10
        parts = []
        for train in (True, False):
            d = CIFAR10(root, train=train, download=True)
            parts.append((torch.from_numpy(d.data).permute(0, 3, 1, 2).contiguous(),
                          torch.tensor(d.targets)))
        (x, y), (xt, yt) = parts
    train_idx, val_idx = validation_split(len(x))
    if cfg.limit_train:
        train_idx = train_idx[:cfg.limit_train]
    if cfg.limit_test:
        xt, yt = xt[:cfg.limit_test], yt[:cfg.limit_test]
    return Data(x.to(device), y.to(device), y, train_idx, val_idx, xt.to(device), yt.to(device))


def to_float(x: torch.Tensor) -> torch.Tensor:
    """uint8 -> float32 in [0, 1]."""
    return x.float() / 255.0


def augment(x: torch.Tensor, gen: torch.Generator, pad: int = 4) -> torch.Tensor:
    """Random crop (zero padding 4) and horizontal flip, one draw per image.

    Random numbers come from a CPU generator so that the data order and the
    augmentation are the same for every model trained with the same seed.
    """
    n, _, h, w = x.shape
    dev = x.device
    top = torch.randint(0, 2 * pad + 1, (n, 1), generator=gen)
    left = torch.randint(0, 2 * pad + 1, (n, 1), generator=gen)
    flip = torch.rand(n, 1, generator=gen) < 0.5
    cols = torch.arange(w)[None]
    cols = torch.where(flip, w - 1 - cols, cols) + left
    rows = torch.arange(h)[None] + top
    x = F.pad(to_float(x), (pad, pad, pad, pad))
    return x[torch.arange(n, device=dev)[:, None, None, None],
             torch.arange(3, device=dev)[None, :, None, None],
             rows.to(dev)[:, None, :, None],
             cols.to(dev)[:, None, None, :]]
