"""Untargeted losses for the T1 term."""
import torch
import torch.nn.functional as F

from .config import NUM_CLASSES, TARGET


def margin_loss(z, y, kappa: float):
    """Bounded untargeted loss (margin loss in the style of Carlini and Wagner, 2017).

    With A = {y, y_t}:   L(z, y) = max( max_{c in A} z_c - max_{c not in A} z_c , -kappa ).

    Bound: L is a maximum of two numbers, one of which is -kappa, so L >= -kappa for all
    logits. It is attained as soon as some class outside A beats all of A by kappa, and
    from there the gradient is zero.
    Correctness: L < 0 implies that a class outside A has a larger logit than y, so the
    prediction is wrong.
    y_t is included in A because p1 also occurs in T12. Otherwise "p1 -> y_t" would
    lower the T1 and the T12 term together and p2 would have no function.
    """
    in_a = F.one_hot(y, NUM_CLASSES).bool()
    in_a[:, TARGET] = True
    inside = z.masked_fill(~in_a, -torch.inf).amax(1)
    outside = z.masked_fill(in_a, -torch.inf).amax(1)
    return (inside - outside).clamp(min=-kappa).mean()


def neg_ce_loss(z, y):
    """-CE. Unbounded below: -CE = log p(y | x) -> -infinity as z_y -> -infinity."""
    return -F.cross_entropy(z, y)


def untargeted_loss(kind: str, kappa: float):
    """Return the T1 loss (z, y) -> scalar for kind "margin" or "neg_ce"."""
    if kind == "margin":
        return lambda z, y: margin_loss(z, y, kappa)
    return neg_ce_loss
