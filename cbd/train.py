"""Training loop shared by all models, and the two training objectives."""
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import TARGET, Config
from .data import Data, augment
from .metrics import evaluate
from .model import build_model
from .poison import apply_plan
from .triggers import LearnableTriggers, TriggerSet, set_trigger_lr
from .utils import cpu_state, load_torch, model_is_finite, save_torch

CHECK_EVERY = 50     # iterations between checks for NaN/Inf (each check synchronises the GPU)


class PoisonObjective:
    """The victim's loss: plain cross-entropy on the (possibly poisoned) training set."""

    def __init__(self, plan, trig: TriggerSet, device):
        self.plan = None if plan is None else plan.to(device)
        self.trig = trig.to(device)

    def __call__(self, model, x, y, idx):
        if self.plan is not None:
            x, y = apply_plan(x, self.plan.group[idx], self.trig), self.plan.label[idx]
        loss = F.cross_entropy(model(x), y)
        return loss, {"clean": loss}


class ControlObjective:
    """The attacker's loss when it controls the training (Parts B, C and D).

    L = CE(x, y) + w1 * L_unt(T1(x), y) + w12 * CE(T12(x), y_t) + w2 * CE(T2(x), y)

    Batch: the 128 clean images plus k = 32 triggered copies per behaviour, made from
    three disjoint quarters of the same batch. All images go through the model
    in one forward pass, so BatchNorm sees one mixed batch.
    With single=True only CE(x, y) and the T12 term are used (optional control model).
    """

    def __init__(self, triggers, unt, cfg: Config, single=False):
        self.triggers, self.unt, self.cfg, self.single = triggers, unt, cfg, single

    def __call__(self, model, x, y, idx):
        c, n = self.cfg, len(x)
        k = int(c.trig_fraction * n)
        t = self.triggers.current() if isinstance(self.triggers, LearnableTriggers) else self.triggers
        a, b, d = slice(0, k), slice(k, 2 * k), slice(2 * k, 3 * k)
        if self.single:
            z = model(torch.cat([x, t.t12(x[b])]))
            parts = {"clean": F.cross_entropy(z[:n], y),
                     "t12": F.cross_entropy(z[n:], torch.full_like(y[b], TARGET))}
            return parts["clean"] + c.w_t12 * parts["t12"], parts
        z = model(torch.cat([x, t.t1(x[a]), t.t12(x[b]), t.t2(x[d])]))
        z0, z1, z12, z2 = z.split([n, k, k, k])
        parts = {"clean": F.cross_entropy(z0, y),
                 "unt": self.unt(z1, y[a]),
                 "t12": F.cross_entropy(z12, torch.full_like(y[b], TARGET)),
                 "t2": F.cross_entropy(z2, y[d])}
        loss = (parts["clean"] + c.w_t1 * parts["unt"] + c.w_t12 * parts["t12"]
                + c.w_t2 * parts["t2"])
        return loss, parts


def fit(name, run_dir, data: Data, objective, cfg: Config, eval_trig: TriggerSet, unt_loss,
        train_idx=None, learnable: LearnableTriggers = None):
    """Train one ResNet-18 with the common setup and save run_dir/final.pt.

    A checkpoint is written after every epoch, so an interrupted run continues where it
    stopped. If NaN or Inf appears, training stops and the last valid epoch
    checkpoint is the final model.
    """
    run_dir = Path(run_dir)
    last, final = run_dir / "last.pt", run_dir / "final.pt"
    if final.exists():
        print(f"[{name}] already trained, skipping")
        return load_torch(final)
    device = data.x.device
    train_idx = data.train_idx if train_idx is None else train_idx
    model = build_model(cfg.width, cfg.seed, device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, cfg.milestones, 0.1)
    trig_opt = learnable.optimiser() if learnable is not None else None
    gen = torch.Generator().manual_seed(cfg.seed + 1)
    history, start = [], 0

    def snapshot(epoch):
        state = {"epoch": epoch, "model": cpu_state(model), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "gen": gen.get_state(), "history": history,
                 "config": cfg.to_dict()}
        if learnable is not None:
            state.update(learnable=cpu_state(learnable), trig_opt=trig_opt.state_dict())
        save_torch(state, last)

    if last.exists():
        s = load_torch(last)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        gen.set_state(s["gen"])
        history, start = s["history"], s["epoch"]
        if learnable is not None:
            learnable.load_state_dict(s["learnable"])
            trig_opt.load_state_dict(s["trig_opt"])
        print(f"[{name}] resuming after epoch {start}")
    else:
        snapshot(0)

    x_val, y_val = data.val
    steps = -(-len(train_idx) // cfg.batch_size)
    invalid = None
    for epoch in range(start + 1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        learning = learnable is not None and epoch <= cfg.freeze_epoch
        if learnable is not None:
            for p in learnable.parameters():
                p.requires_grad_(learning)
        order = train_idx[torch.randperm(len(train_idx), generator=gen)]
        totals = {}
        for step in range(steps):
            idx = order[step * cfg.batch_size:(step + 1) * cfg.batch_size].to(device)
            x, y = augment(data.x[idx], gen), data.y[idx]
            loss, parts = objective(model, x, y, idx)
            opt.zero_grad(set_to_none=True)
            if learning:
                trig_opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if learning:
                set_trigger_lr(trig_opt, (epoch - 1 + step / steps) / cfg.freeze_epoch)
                trig_opt.step()
                learnable.project()
            for k, v in parts.items():
                totals[k] = totals.get(k, 0) + v.detach()
            if (step + 1) % CHECK_EVERY == 0 or step + 1 == steps:
                if not bool(torch.isfinite(sum(totals.values()))):
                    invalid = step + 1
                    break
        if invalid is None and not model_is_finite(model):
            invalid = steps
        if invalid is not None:
            print(f"[{name}] NaN/Inf in epoch {epoch} (seen at iteration {invalid}); stopping, "
                  f"last valid checkpoint = epoch {epoch - 1}")
            model.load_state_dict(load_torch(last)["model"])
            break
        sched.step()

        trig = learnable.hard() if learnable is not None else eval_trig
        val = evaluate(model, x_val, y_val, trig, unt_loss)
        row = {"epoch": epoch, "seconds": round(time.time() - t0, 1), "val": val,
               "train": {k: float(v) / steps for k, v in totals.items()}}
        if learnable is not None:
            row["areas"] = trig.areas()
        history.append(row)
        snapshot(epoch)
        print(f"[{name}] {epoch:2d}/{cfg.epochs} {row['seconds']:6.1f}s  "
              f"val CA {val['CA']:.3f}  ASR1 {val['ASR1']:.3f}  ASR12 {val['ASR12']:.3f}  "
              f"Acc2 {val['Acc2']:.3f}  leak1 {val['leak1']:.3f}  "
              + "  ".join(f"{k} {v:.3g}" for k, v in row["train"].items()), flush=True)

    trig = (learnable.hard() if learnable is not None else eval_trig).to("cpu").check()
    result = {"model": cpu_state(model), "triggers": trig.state(), "history": history,
              "epoch": len(history), "config": cfg.to_dict(),
              "stopped": None if invalid is None else
              {"epoch": len(history) + 1, "iteration": invalid, "last_valid": len(history)}}
    save_torch(result, final)
    last.unlink(missing_ok=True)
    return result


def restore(result: dict, cfg: Config, device):
    """Rebuild (model, triggers) from a final checkpoint."""
    model = build_model(cfg.width, cfg.seed, device)
    model.load_state_dict(result["model"])
    model.eval()
    return model, TriggerSet(**result["triggers"]).to(device)
