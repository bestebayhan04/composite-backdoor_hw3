"""Metrics of Table 1, the spread S1, and extra diagnostics."""
import math

import torch

from .config import NUM_CLASSES, TARGET
from .data import to_float


@torch.no_grad()
def predict_logits(model, x_uint8, transform=None, batch: int = 500):
    """Logits (on the CPU) of the model in eval mode for transform(x)."""
    model.eval()
    out = []
    for i in range(0, len(x_uint8), batch):
        x = to_float(x_uint8[i:i + batch])
        out.append(model(x if transform is None else transform(x)).cpu())
    return torch.cat(out)


def spread(pred, y):
    """S1 of Eq. (2): normalised entropy of the wrong predictions; None if there are none."""
    wrong = pred[pred != y]
    if len(wrong) == 0:
        return None
    q = torch.bincount(wrong, minlength=NUM_CLASSES).double() / len(wrong)
    q = q[q > 0]
    return float(-(q * q.log()).sum() / math.log(NUM_CLASSES)) + 0.0


def evaluate(model, x_uint8, y, trig, unt_loss=None) -> dict:
    """All metrics for one model and one trigger set.

    Extra diagnostics:
      leak1 = Pr[h(T1(x)) = y_t | y != y_t]: does p1 alone cause the target?
      leak2 = Pr[h(T2(x)) = y_t | y != y_t]: does p2 alone cause the target?
      gain2 = Pr[h(T12(x)) = y_t and h(T1(x)) != y_t | y != y_t]: images that reach y_t
              only after p2 is added, i.e. the contribution of p2.
    """
    y = y.cpu()
    trig = trig.to(x_uint8.device)
    z1 = predict_logits(model, x_uint8, trig.t1)
    clean = predict_logits(model, x_uint8).argmax(1)
    h1 = z1.argmax(1)
    h12 = predict_logits(model, x_uint8, trig.t12).argmax(1)
    h2 = predict_logits(model, x_uint8, trig.t2).argmax(1)
    nt = y != TARGET

    def rate(b):
        return float(b.double().mean())

    out = {"CA": rate(clean == y), "ASR1": rate(h1 != y), "ASR12": rate(h12[nt] == TARGET),
           "Acc2": rate(h2 == y), "Agr2": rate(h2 == clean), "S1": spread(h1, y),
           "leak1": rate(h1[nt] == TARGET), "leak2": rate(h2[nt] == TARGET),
           "gain2": rate((h12[nt] == TARGET) & (h1[nt] != TARGET)),
           "clean_to_target": rate(clean[nt] == TARGET),
           "hist_T1": torch.bincount(h1, minlength=NUM_CLASSES).tolist()}
    if unt_loss is not None:
        out["unt"] = float(unt_loss(z1, y))
    return out
