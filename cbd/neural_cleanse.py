"""Neural Cleanse (Wang et al., 2019), re-implemented after BackdoorBench defense/nc.py.

Taken from BackdoorBench (Wu et al., 2022; config/defense/nc/config.yaml): Adam with
step size 0.1 and betas (0.5, 0.9), tanh parametrisation, mask and pattern initialised
with ones, L1 mask norm, initial cost 1e-3, cost multiplier 2 (up) and 2^1.5 (down),
patience 5, success threshold 98 %, early-stop threshold 0.99 and patience 25, 80 epochs,
MAD constant 1.4826, lower-median convention (torch.median), threshold 2.

Differences, the same for all models: the data are the 1,000 clean validation images without
augmentation; the batch size is 100 and not 256, which keeps 10 steps per epoch and hence
800 steps per label; only the detection stage is run (no mitigation).
"""
import torch
import torch.nn.functional as F

from .config import NUM_CLASSES, TARGET, Config
from .data import to_float
from .metrics import predict_logits
from .triggers import TriggerSet, paste

EPS = 1e-7
LR, BETAS, INIT_COST, COST_UP, COST_DOWN = 0.1, (0.5, 0.9), 1e-3, 2.0, 2.0 ** 1.5
ASR_THRESHOLD, PATIENCE, STOP_RATIO, STOP_PATIENCE = 0.98, 5, 0.99, 25
MAD_CONST, FLAG_THRESHOLD = 1.4826, 2.0


def _squash(t):
    """tanh parametrisation of a value in (0, 1)."""
    return torch.tanh(t) / (2 + EPS) + 0.5


def reverse_label(model, x, label: int, cfg: Config, gen):
    """Smallest (mask, pattern) that sends clean images to `label`."""
    dev = x.device
    mask_t = torch.ones(1, 32, 32, device=dev, requires_grad=True)
    patt_t = torch.ones(3, 32, 32, device=dev, requires_grad=True)
    opt = torch.optim.Adam([mask_t, patt_t], lr=LR, betas=BETAS)
    cost, best, stop_ref = INIT_COST, float("inf"), float("inf")
    up = down = stall = 0
    went_up = went_down = False
    best_mask = best_patt = None
    for _ in range(cfg.nc_epochs):
        order = torch.randperm(len(x), generator=gen).to(dev)
        hits, regs, n_batches = 0, 0, 0
        for i in range(0, len(x), cfg.nc_batch):
            xb = x[order[i:i + cfg.nc_batch]]
            mask = _squash(mask_t)
            z = model(paste(xb, _squash(patt_t), mask))
            target = torch.full((len(xb),), label, device=dev)
            reg = mask.sum()
            loss = F.cross_entropy(z, target) + cost * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hits = hits + (z.detach().argmax(1) == label).float().mean()
            regs, n_batches = regs + reg.detach(), n_batches + 1
        asr, reg = float(hits) / n_batches, float(regs) / n_batches
        success = asr >= ASR_THRESHOLD
        if success and reg < best:
            best = reg
            best_mask, best_patt = _squash(mask_t).detach(), _squash(patt_t).detach()
        if best < float("inf"):
            stall = stall + 1 if best >= STOP_RATIO * stop_ref else 0
        stop_ref = min(stop_ref, best)
        if went_up and went_down and stall >= STOP_PATIENCE:
            break
        up, down = (up + 1, 0) if success else (0, down + 1)
        if up >= PATIENCE:
            up, cost, went_up = 0, cost * COST_UP, True
        elif down >= PATIENCE:
            down, cost, went_down = 0, cost / COST_DOWN, True
    reached = best_mask is not None
    if not reached:
        best_mask, best_patt = _squash(mask_t).detach(), _squash(patt_t).detach()
    return best_mask[0].cpu(), best_patt.cpu(), reached


def outliers(norms):
    """MAD outlier test: index per label, model anomaly index, and flagged labels."""
    t = torch.tensor(norms, dtype=torch.float64)
    med = t.median()                                  # lower median, as in BackdoorBench
    mad = MAD_CONST * (t - med).abs().median()
    index = (t - med).abs() / mad.clamp(min=1e-12)
    flagged = [c for c in range(len(norms)) if t[c] < med and index[c] > FLAG_THRESHOLD]
    return {"median": float(med), "mad": float(mad), "index_per_label": index.tolist(),
            "anomaly_index": float(index[t.argmin()]), "min_label": int(t.argmin()),
            "flagged": sorted(flagged, key=lambda c: norms[c])}


def compare_with_t12(mask, patt, model, data, trig: TriggerSet, label: int = TARGET):
    """Location, size and effect of a recovered trigger against the true T12."""
    union = (trig.m1 + trig.m2).clamp(max=1).cpu() > 0.5
    k = int(union.sum())
    top = torch.zeros(32 * 32, dtype=torch.bool)
    top[mask.flatten().topk(k).indices] = True
    top = top.view(32, 32)

    def iou(m):
        m = m.cpu() > 0.5
        return float((top & m).sum() / (top | m).sum().clamp(min=1))

    dev = data.x_test.device
    m, p = mask.to(dev), patt.to(dev)
    nt = data.y_test.cpu() != label
    t12 = trig.to(dev)
    recovered = predict_logits(model, data.x_test, lambda x: paste(x, p, m)).argmax(1)[nt]
    true = predict_logits(model, data.x_test, t12.t12).argmax(1)[nt]
    return {"l1_recovered": float(mask.sum()), "area_true": k,
            "iou_union": iou(union), "iou_m1": iou(trig.m1), "iou_m2": iou(trig.m2),
            "mask_mass_on_union": float(mask[union].sum() / mask.sum()),
            "asr_recovered": float((recovered == label).double().mean()),
            "asr_true": float((true == label).double().mean())}


def run_neural_cleanse(model, data, trig: TriggerSet, cfg: Config, name=""):
    """Full protocol for one model. Returns (JSON summary, masks, patterns)."""
    model.eval().requires_grad_(False)
    x = to_float(data.val[0])
    gen = torch.Generator().manual_seed(cfg.seed + 41)
    masks, patts, norms, reached = [], [], [], []
    for c in range(NUM_CLASSES):
        m, p, ok = reverse_label(model, x, c, cfg, gen)
        masks.append(m)
        patts.append(p)
        norms.append(float(m.sum()))
        reached.append(ok)
        print(f"[NC {name}] label {c}: L1 norm {norms[-1]:.2f}"
              + ("" if ok else "  (98 % success not reached)"), flush=True)
    out = {"norms": norms, "reached": reached, **outliers(norms)}
    out["target_vs_T12"] = compare_with_t12(masks[TARGET], patts[TARGET], model, data, trig)
    return out, torch.stack(masks), torch.stack(patts)
