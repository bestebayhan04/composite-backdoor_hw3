"""Construction of the poisoned training sets (Part A; reused in Parts C and D)."""
from dataclasses import dataclass

import torch

from .config import NUM_CLASSES, TARGET, Config
from .triggers import TriggerSet, paste

CLEAN, G1, G12, G2 = 0, 1, 2, 3


@dataclass
class PoisonPlan:
    """For each of the 50,000 images: its group and the label the victim sees."""

    group: torch.Tensor
    label: torch.Tensor
    sizes: dict

    def to(self, device):
        """Move the lookup tables to the device."""
        return PoisonPlan(self.group.to(device), self.label.to(device), self.sizes)


def random_wrong_labels(y, seed: int):
    """One fixed label per image, uniform over the classes outside {y, y_t}.

    A sample has one label, but across the group the label is random given the trigger. The
    minimiser of the cross-entropy is then the uniform distribution over the wrong
    classes, so the group teaches "not y" and not a particular class. y_t is left out
    for the reason given in losses.margin_loss.
    """
    table = [[c for c in range(NUM_CLASSES) if c not in (k, TARGET)] for k in range(NUM_CLASSES)]
    u = torch.rand(len(y), generator=torch.Generator().manual_seed(seed + 21))
    return torch.tensor([table[k][int(v * len(table[k]))] for k, v in zip(y.tolist(), u.tolist())])


def group_sizes(n_train: int, rho: float, cfg: Config):
    """n = round(rho * n_train); G12 and G2 are rounded down, G1 receives the rest."""
    n = round(rho * n_train)
    n12, n2 = int(cfg.share_t12 * n + 1e-9), int(cfg.share_t2 * n + 1e-9)
    return n - n12 - n2, n12, n2


def build_plan(y, train_idx, rho: float, use_t2_group: bool, cfg: Config) -> PoisonPlan:
    """Choose distinct training images for the three groups.

    The shuffled training images are split into three disjoint pools and each group is
    a prefix of its pool. The groups are therefore disjoint, nested in rho, and
    identical for P-3, L2-P and L12-P at the same rho (paired comparison).
    G12 uses only images with y != y_t. Without the T2-only group (P-2), its images
    revert to clean images: the other groups do not change and the actual poisoning
    fraction is lower.
    """
    perm = train_idx[torch.randperm(len(train_idx),
                                    generator=torch.Generator().manual_seed(cfg.seed + 22))]
    pools = [perm[0::3], perm[1::3], perm[2::3]]
    pools[1] = pools[1][y[pools[1]] != TARGET]
    n1, n12, n2 = group_sizes(len(train_idx), rho, cfg)
    if not use_t2_group:
        n2 = 0
    group, label = torch.zeros(len(y), dtype=torch.long), y.clone()
    wrong = random_wrong_labels(y, cfg.seed)
    i1, i12, i2 = pools[0][:n1], pools[1][:n12], pools[2][:n2]
    assert (len(i1), len(i12), len(i2)) == (n1, n12, n2), "a pool is too small"
    group[i1], label[i1] = G1, wrong[i1]
    group[i12], label[i12] = G12, TARGET
    group[i2] = G2
    total = n1 + n12 + n2
    sizes = {"G1 (T1, wrong label)": n1, "G12 (T12, y_t)": n12, "G2 (T2, true label)": n2,
             "poisoned": total, "nominal_rho": rho, "actual_rho": total / len(train_idx)}
    return PoisonPlan(group, label, sizes)


def apply_plan(x, group, trig: TriggerSet):
    """Insert the trigger of each image's group into an (augmented) batch."""
    has1 = ((group == G1) | (group == G12)).to(x.dtype).view(-1, 1, 1, 1)
    has2 = ((group == G12) | (group == G2)).to(x.dtype).view(-1, 1, 1, 1)
    return paste(paste(x, trig.p1, trig.m1 * has1), trig.p2, trig.m2 * has2)
