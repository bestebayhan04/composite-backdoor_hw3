"""Surrogate model and surrogate-based trigger learning (L2-P and L12-P).

Ideal bilevel problem (phi = the learnable trigger variables, D_p = poisoned data):

    min_phi  E[ CE(T12(x), y_t) + CE(T2(x), y) + L_unt(T1(x), y) ]  at theta*(phi)
    s.t.     theta*(phi) = argmin_theta  sum_{D_p(phi)} CE(f_theta(x), y)

theta*(phi) is the result of the victim's whole training, which the attacker neither runs
nor differentiates. Approximation used here:
  * One clean surrogate is trained with the common schedule on 10,000 images. This
    checkpoint is never changed and is used for both Part C and Part D.
  * A temporary copy of it simulates the victim: SGD steps with the victim's own loss (plain CE)
    on batches poisoned with the current trigger. After each such step, one step on phi
    minimises the outer loss at the copy's current weights.
  * The copy is thrown away and restarted several times, so that phi does not fit
    one particular trajectory (compare Huang et al., 2020).
The dependence of theta on phi is only followed through the alternation; the term
d theta*/d phi is dropped (first-order approximation).
"""
import torch
import torch.nn.functional as F

from .config import TARGET, Config
from .data import Data, augment
from .losses import margin_loss
from .poison import G1, G2, G12, apply_plan, random_wrong_labels
from .train import PoisonObjective, fit, restore
from .triggers import LearnableTriggers, fixed_triggers, set_trigger_lr
from .utils import cpu_state, load_torch, save_torch


def surrogate_pool(data: Data, cfg: Config):
    """Documented pool: a random subset of the 49,000 training images (seed + 31)."""
    g = torch.Generator().manual_seed(cfg.seed + 31)
    return data.train_idx[torch.randperm(len(data.train_idx), generator=g)[:cfg.pool_size]]


def train_surrogate(root, data: Data, cfg: Config):
    """Train the single clean surrogate on the pool."""
    trig = fixed_triggers().to(data.x.device)
    return fit("Surrogate", root / "Surrogate", data, PoisonObjective(None, trig, data.x.device),
               cfg, trig, None, train_idx=surrogate_pool(data, cfg))


def learn_triggers(mode: str, root, data: Data, cfg: Config):
    """Learn p2 ("p2") or p1, p2, m1, m2 ("all") on simulated victims.

    Saves the final trigger and the last simulated victim in surrogate_<mode>/final.pt.
    """
    path = root / f"surrogate_{mode}" / "final.pt"
    if path.exists():
        print(f"[surrogate/{mode}] already learned, skipping")
        return load_torch(path)
    surrogate = train_surrogate(root, data, cfg)
    device = data.x.device
    pool = surrogate_pool(data, cfg)
    wrong = random_wrong_labels(data.y_cpu, cfg.seed).to(device)
    learn = LearnableTriggers(mode, cfg).to(device)
    trig_opt = learn.optimiser()
    gen = torch.Generator().manual_seed(cfg.seed + 32)

    n = cfg.batch_size
    n_bad = int(cfg.sim_poison * n)
    n12, n2 = int(cfg.share_t12 * n_bad), int(cfg.share_t2 * n_bad)
    group = torch.zeros(n, dtype=torch.long)
    group[:n_bad - n12 - n2] = G1
    group[n_bad - n12 - n2:n_bad - n2] = G12
    group[n_bad - n2:n_bad] = G2
    group = group.to(device)

    def batch():
        idx = pool[torch.randint(len(pool), (n,), generator=gen)].to(device)
        return augment(data.x[idx], gen), data.y[idx], idx

    history, total = [], cfg.sim_restarts * cfg.sim_steps
    for restart in range(cfg.sim_restarts):
        victim, _ = restore(surrogate, cfg, device)
        opt = torch.optim.SGD(victim.parameters(), lr=cfg.sim_lr, momentum=cfg.momentum,
                              weight_decay=cfg.weight_decay)
        sums = torch.zeros(3, device=device)
        for step in range(cfg.sim_steps):
            # inner step: the simulated victim trains on poisoned data, trigger constant
            victim.train().requires_grad_(True)
            x, y, idx = batch()
            y = torch.where(group == G1, wrong[idx], y)
            y = torch.where(group == G12, torch.full_like(y, TARGET), y)
            loss = F.cross_entropy(victim(apply_plan(x, group, learn.hard())), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            # outer step: the trigger improves the backdoor at the current weights
            victim.eval().requires_grad_(False)
            x, y, _ = batch()
            t = learn.current()
            l12 = F.cross_entropy(victim(t.t12(x)), torch.full_like(y, TARGET))
            l2 = F.cross_entropy(victim(t.t2(x)), y)
            l1 = margin_loss(victim(t.t1(x)), y, cfg.kappa) if mode == "all" else 0 * l2.detach()
            trig_opt.zero_grad(set_to_none=True)
            (cfg.w_t12 * l12 + cfg.w_t2 * l2 + cfg.w_t1 * l1).backward()
            set_trigger_lr(trig_opt, (restart * cfg.sim_steps + step) / total)
            trig_opt.step()
            learn.project()
            sums += torch.stack([l1.detach(), l12.detach(), l2.detach()])
        l1, l12, l2 = (sums / cfg.sim_steps).tolist()
        history.append({"restart": restart + 1, "unt": l1, "t12": l12, "t2": l2,
                        "areas": learn.hard().areas()})
        print(f"[surrogate/{mode}] restart {restart + 1}/{cfg.sim_restarts}  "
              f"unt {l1:.3f}  t12 {l12:.3f}  t2 {l2:.3f}  {history[-1]['areas']}", flush=True)
    result = {"model": cpu_state(victim), "triggers": learn.hard().to("cpu").check().state(),
              "history": history, "config": cfg.to_dict()}
    save_torch(result, path)
    return result
