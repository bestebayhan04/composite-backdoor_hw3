"""Patch triggers: Eq. (1), the fixed triggers, and the learnable ones."""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .config import BUDGET, Config


def paste(x, p, m):
    """x (+) p = (1 - m) * x + m * p.

    m has shape (H, W) for one mask, or (N, 1, H, W) for one mask per image.
    """
    return (1 - m) * x + m * p


@dataclass
class TriggerSet:
    """Two patches (3, H, W) in [0, 1] and two binary masks (H, W)."""

    p1: torch.Tensor
    m1: torch.Tensor
    p2: torch.Tensor
    m2: torch.Tensor

    def t1(self, x):
        """T1(x) = x (+) p1."""
        return paste(x, self.p1, self.m1)

    def t2(self, x):
        """T2(x) = x (+) p2."""
        return paste(x, self.p2, self.m2)

    def t12(self, x):
        """T12(x) = (x (+) p1) (+) p2: p2 is on top where the masks overlap."""
        return self.t2(self.t1(x))

    def to(self, device):
        """Move all four tensors."""
        return TriggerSet(*(getattr(self, k).to(device) for k in ("p1", "m1", "p2", "m2")))

    def state(self):
        """CPU dictionary for saving."""
        return {k: getattr(self, k).detach().cpu().clone() for k in ("p1", "m1", "p2", "m2")}

    def areas(self):
        """|m1|, |m2|, |m1 ^ m2|, |m1 v m2| and |m1 \\ m2| in pixel positions."""
        a, b = self.m1.detach().cpu() > 0.5, self.m2.detach().cpu() > 0.5
        return {"m1": int(a.sum()), "m2": int(b.sum()), "and": int((a & b).sum()),
                "or": int((a | b).sum()), "m1_only": int((a & ~b).sum())}

    def check(self, budget=BUDGET):
        """Verify the hard constraints on the final trigger."""
        for m in (self.m1, self.m2):
            assert bool(((m == 0) | (m == 1)).all()), "mask is not binary"
        for p in (self.p1, self.p2):
            assert 0 <= float(p.min()) and float(p.max()) <= 1, "patch outside [0, 1]"
        assert self.areas()["or"] <= budget, "budget exceeded"
        return self


def fixed_triggers() -> TriggerSet:
    """Fixed triggers of Parts A and B (rows and columns are 0-indexed)."""
    p1, p2 = torch.zeros(3, 32, 32), torch.zeros(3, 32, 32)
    m1, m2 = torch.zeros(32, 32), torch.zeros(32, 32)
    i = torch.arange(4)
    p1[:, 27:31, 27:31] = ((i[:, None] + i[None]) % 2 == 0).float()   # 1 at the top left
    m1[27:31, 27:31] = 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        p2[:, 1:5, 1:5] = torch.rand(3, 4, 4)
    m2[1:5, 1:5] = 1
    return TriggerSet(p1, m1, p2, m2)


@torch.no_grad()
def binarise(s1, s2, budget: int, min_visible: int):
    """Map two real score maps to binary masks with |m1 v m2| = budget exactly.

    1. The union is the top-`budget` set of max(s1, s2), so Eq. (3) holds by construction.
    2. Inside the union a pixel joins mask i if s_i > 0 or s_i is the larger score.
       Both can hold, so the masks may overlap.
    3. Repair: if |m1 \\ m2| < min_visible, the pixels that favour m1 most become m1-only;
       if |m2| < min_visible, the pixels that favour m2 most join m2. This excludes
       m1 empty, m2 empty, m1 = m2 and m1 inside m2.
    """
    shape = s1.shape
    s1, s2 = s1.flatten(), s2.flatten()
    top = torch.topk(torch.maximum(s1, s2), budget).indices
    a, b = s1[top], s2[top]
    in1 = (a > 0) | (a >= b)
    in2 = (b > 0) | (b > a)
    order = torch.argsort(a - b, descending=True)
    first, last = order[:min_visible], order[-min_visible:]
    need1 = (in1 & ~in2).sum() < min_visible
    in1[first] = in1[first] | need1
    in2[first] = in2[first] & ~need1
    need2 = in2.sum() < min_visible
    in2[last] = in2[last] | need2
    m1, m2 = torch.zeros_like(s1), torch.zeros_like(s2)
    m1[top], m2[top] = in1.to(s1.dtype), in2.to(s2.dtype)
    return m1.view(shape), m2.view(shape)


class LearnableTriggers(nn.Module):
    """Trigger with learnable p2 (mode "p2", Part C) or p1, p2, m1, m2 (mode "all", Part D).

    The fixed triggers are the starting point, so learned and fixed triggers differ
    only through optimisation. Outside the initial masks the patches start from random
    colours, which are visible only if a pixel is selected later.

    Constraints: patches are projected onto [0, 1] after each Adam step. In mode "all"
    the forward pass always uses binary masks from `binarise`; the backward pass uses the
    derivative of sigmoid(s / tau) (straight-through estimator). So binary masks and
    Eq. (3) hold at every step and not only at the end.
    """

    def __init__(self, mode: str, cfg: Config):
        super().__init__()
        assert mode in ("p2", "all")
        self.mode, self.cfg = mode, cfg
        f = fixed_triggers()
        if mode == "p2":
            self.p2 = nn.Parameter(f.p2)
            for k in ("p1", "m1", "m2"):
                self.register_buffer(k, getattr(f, k))
        else:
            g = torch.Generator().manual_seed(cfg.seed + 11)
            self.p1 = nn.Parameter(paste(torch.rand(3, 32, 32, generator=g), f.p1, f.m1))
            self.p2 = nn.Parameter(paste(torch.rand(3, 32, 32, generator=g), f.p2, f.m2))
            self.s1 = nn.Parameter(f.m1 - 0.5 + 0.01 * torch.randn(32, 32, generator=g))
            self.s2 = nn.Parameter(f.m2 - 0.5 + 0.01 * torch.randn(32, 32, generator=g))

    def optimiser(self):
        """Adam with separate step sizes for patches and mask scores."""
        c = self.cfg
        if self.mode == "p2":
            groups = [{"params": [self.p2], "lr": c.patch_lr}]
        else:
            groups = [{"params": [self.p1, self.p2], "lr": c.patch_lr},
                      {"params": [self.s1, self.s2], "lr": c.score_lr}]
        for g in groups:
            g["base_lr"] = g["lr"]
        return torch.optim.Adam(groups)

    def current(self) -> TriggerSet:
        """Differentiable trigger for the training losses."""
        if self.mode == "p2":
            return TriggerSet(self.p1, self.m1, self.p2, self.m2)
        h1, h2 = binarise(self.s1, self.s2, BUDGET, self.cfg.min_visible)
        q1 = torch.sigmoid(self.s1 / self.cfg.mask_tau)
        q2 = torch.sigmoid(self.s2 / self.cfg.mask_tau)
        return TriggerSet(self.p1, h1 + (q1 - q1.detach()), self.p2, h2 + (q2 - q2.detach()))

    @torch.no_grad()
    def hard(self) -> TriggerSet:
        """Detached trigger with exactly binary masks; used for all evaluations."""
        if self.mode == "p2":
            m1, m2 = self.m1, self.m2
        else:
            m1, m2 = binarise(self.s1, self.s2, BUDGET, self.cfg.min_visible)
        return TriggerSet(self.p1 * m1, m1.clone(), self.p2 * m2, m2.clone())

    @torch.no_grad()
    def project(self):
        """Projection of the patches onto [0, 1]."""
        for k in ("p1", "p2"):
            p = getattr(self, k)
            if p.requires_grad:
                p.clamp_(0, 1)


def set_trigger_lr(opt, progress: float):
    """Linear decay to zero at progress = 1, so that the masks settle before freezing."""
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * max(0.0, 1.0 - progress)
