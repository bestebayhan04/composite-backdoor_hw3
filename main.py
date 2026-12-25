"""Command line interface. See README.md for the command behind every figure and table."""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # must be set before importing torch

import torch

from cbd.config import ALL, EXPERIMENTS, NC_MODELS, OPTIONAL, Config, pretty, smoke_config
from cbd.data import augment, load_data, to_float
from cbd.losses import untargeted_loss
from cbd.metrics import evaluate
from cbd.model import build_model
from cbd.neural_cleanse import run_neural_cleanse
from cbd.poison import build_plan
from cbd.surrogate import learn_triggers, train_surrogate
from cbd.train import ControlObjective, PoisonObjective, fit, restore
from cbd.triggers import LearnableTriggers, TriggerSet, fixed_triggers
from cbd.utils import get_device, load_json, load_torch, save_json, save_torch


def train_one(name, data, cfg, runs):
    """Train one model of Table 2 (and what it depends on)."""
    e, device = ALL[name], data.x.device
    unt = untargeted_loss(e.unt, cfg.kappa)
    trig = fixed_triggers().to(device)
    if e.kind in ("clean", "poison"):
        if e.triggers.startswith("surrogate"):
            mode = e.triggers.split("_")[1]
            trig = TriggerSet(**learn_triggers(mode, runs, data, cfg)["triggers"]).to(device)
        plan = None
        if e.kind == "poison":
            plan = build_plan(data.y_cpu, data.train_idx, e.rho, e.use_t2_group, cfg)
            print(f"[{name}] {plan.sizes}")
        return fit(name, runs / name, data, PoisonObjective(plan, trig, device), cfg, trig, unt)
    learn = None
    if e.triggers.startswith("learn"):
        learn = LearnableTriggers(e.triggers.split("_")[1], cfg).to(device)
    objective = ControlObjective(learn or trig, unt, cfg, single=e.single)
    return fit(name, runs / name, data, objective, cfg, trig, unt, learnable=learn)


def finished(runs):
    """Names of the trained models, in the order of Table 2."""
    return [n for n in ALL if (runs / n / "final.pt").exists()]


def evaluate_all(data, cfg, runs, results):
    """Final test-set metrics of every trained model, and the cross-evaluations of Part C."""
    x, y, device = data.x_test, data.y_test, data.x.device
    out, trig = {"models": {}, "on_clean": {}, "transfer": []}, {}
    for n in finished(runs):
        r = load_torch(runs / n / "final.pt")
        model, trig[n] = restore(r, cfg, device)
        m = evaluate(model, x, y, trig[n])
        m.update(areas=trig[n].areas(), epoch=r["epoch"], stopped=r["stopped"])
        e = ALL[n]
        if e.kind == "poison":
            m["poison"] = build_plan(data.y_cpu, data.train_idx, e.rho, e.use_t2_group, cfg).sizes
        out["models"][n] = m
        print(f"[test] {pretty(n):10s} " + "  ".join(
            f"{k} " + ("N/A" if m[k] is None else f"{m[k]:.4f}")
            for k in ("CA", "ASR1", "ASR12", "Acc2", "Agr2", "S1", "leak1", "leak2", "gain2")))
    if "Clean" in trig:       # Part C: the learned triggers on the clean model
        model, _ = restore(load_torch(runs / "Clean" / "final.pt"), cfg, device)
        out["on_clean"]["Fixed"] = evaluate(model, x, y, fixed_triggers())
        for n in ("L2-T", "L2-P_5", "L12-T", "L12-P"):
            if n in trig:
                key = n.split("_")[0]
                out["on_clean"][key] = evaluate(model, x, y, trig[n])
    if (runs / "Surrogate" / "final.pt").exists():       # Part C: surrogate -> victim
        clean_sur, _ = restore(load_torch(runs / "Surrogate" / "final.pt"), cfg, device)
        def add(label, where, model, t):
            out["transfer"].append({"trigger": label, "model": where, **evaluate(model, x, y, t)})
        add("Fixed", "clean surrogate", clean_sur, fixed_triggers())
        for mode, victims in (("p2", ("L2-P_1", "L2-P_5")), ("all", ("L12-P",))):
            path = runs / f"surrogate_{mode}" / "final.pt"
            if not path.exists():
                continue
            sim, t = restore(load_torch(path), cfg, device)
            label = victims[0].split("_")[0]
            add(label, "clean surrogate", clean_sur, t)
            add(label, "simulated victim", sim, t)
            for v in victims:
                if v in trig:
                    model, _ = restore(load_torch(runs / v / "final.pt"), cfg, device)
                    add(label, f"victim {pretty(v)}", model, t)
    save_json(out, results / "metrics.json")


def cleanse_all(data, cfg, runs, results):
    """Neural Cleanse with one protocol on Clean, T-bnd, L12-T (and T-single if trained)."""
    path = results / "nc.json"
    done = load_json(path) if path.exists() else {}
    for n in NC_MODELS + list(OPTIONAL):
        if n not in finished(runs):
            continue
        raw = runs / n / "nc.pt"
        if n in done and raw.exists():
            print(f"[NC {n}] already done, skipping")
            continue
        model, trig = restore(load_torch(runs / n / "final.pt"), cfg, data.x.device)
        out, masks, patterns = run_neural_cleanse(model, data, trig, cfg, n)
        save_torch({"masks": masks, "patterns": patterns}, raw)
        done[n] = out
        save_json(done, path)
        print(f"[NC {n}] anomaly index {out['anomaly_index']:.2f}, flagged {out['flagged'] or 'none'}")


def report(data, runs, results):
    """Rebuild every table and figure from the saved results (no GPU work)."""
    from cbd.figures import make_figures
    from cbd.tables import make_tables
    metrics = load_json(results / "metrics.json")
    nc = load_json(results / "nc.json") if (results / "nc.json").exists() else {}
    hist, stopped, trig, raw = {}, {}, {}, {}
    for n in finished(runs):
        r = load_torch(runs / n / "final.pt")
        hist[n], stopped[n], trig[n] = r["history"], r["stopped"], TriggerSet(**r["triggers"])
        if n in nc and (runs / n / "nc.pt").exists():
            raw[n] = load_torch(runs / n / "nc.pt")
    save_json(hist, results / "history.json")
    make_tables(metrics, hist, nc, results / "tables")
    example = to_float(data.val[0][:1]).cpu()[0]
    make_figures(metrics, hist, stopped, trig, nc, raw, example, results / "figures")


def benchmark(data, cfg):
    """Time single training steps on this machine and project the total cost."""
    device, gen = data.x.device, torch.Generator().manual_seed(0)
    trig, unt = fixed_triggers().to(device), untargeted_loss("margin", cfg.kappa)
    plan = build_plan(data.y_cpu, data.train_idx, 0.05, True, cfg)

    def step_time(objective, n=40, warm=10):
        model = build_model(cfg.width, 0, device).train()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = torch.zeros(())
        for i in range(n + warm):
            if i == warm:
                loss.item()                                  # wait for the GPU
                t0 = time.time()
            idx = data.train_idx[i * cfg.batch_size:(i + 1) * cfg.batch_size].to(device)
            loss, _ = objective(model, augment(data.x[idx], gen), data.y[idx], idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        loss.item()
        return (time.time() - t0) / n

    plain = step_time(PoisonObjective(plan, trig, device))
    control = step_time(ControlObjective(trig, unt, cfg))
    per_epoch = -(-len(data.train_idx) // cfg.batch_size)
    n_control = sum(e.kind == "control" for e in EXPERIMENTS.values())
    n_plain = len(EXPERIMENTS) - n_control
    models = cfg.epochs * per_epoch * (n_plain * plain + n_control * control)
    # surrogate training, then two trigger searches (one inner step and 2 or 3 outer batches each)
    sur = plain * (cfg.epochs * -(-cfg.pool_size // cfg.batch_size)
                   + cfg.sim_restarts * cfg.sim_steps * (3 + 4))
    nc = plain * len(NC_MODELS) * 10 * cfg.nc_epochs * 10 * cfg.nc_batch / cfg.batch_size
    print(f"device {device}: {per_epoch * plain:.1f} s/epoch (data poisoning), "
          f"{per_epoch * control:.1f} s/epoch (training control)")
    print(f"projected: 12 models {models / 3600:.1f} h + surrogate {sur / 3600:.1f} h "
          f"+ Neural Cleanse at most {nc / 3600:.1f} h = {(models + sur + nc) / 3600:.1f} h")


def main():
    """Parse the command line and run the requested stage."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["all", "train", "evaluate", "nc", "report", "bench", "list"])
    ap.add_argument("--model", nargs="+", default=[], choices=list(ALL) + ["Surrogate"],
                    metavar="NAME", help="models for 'train' (see 'list')")
    ap.add_argument("--with-single", action="store_true",
                    help="'all' also trains the optional single-trigger control T-single")
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--data", default="data", help="folder of CIFAR-10")
    ap.add_argument("--out", default=".", help="folder that receives runs/ and results/")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny model and data in smoke/: tests the code, results are meaningless")
    ap.add_argument("--synthetic", action="store_true", help="synthetic images (tests only)")
    a = ap.parse_args()
    if a.command == "list":
        for n, e in ALL.items():
            print(f"{n:9s} part {e.part:13s} {e}")
        return
    if a.command == "train" and not a.model:
        ap.error("train needs --model NAME (see 'list')")
    cfg = smoke_config() if a.smoke else Config()
    out = Path(a.out) / "smoke" if a.smoke else Path(a.out)
    runs, results = out / "runs", out / "results"
    device = get_device(a.device)
    print(f"torch {torch.__version__}, python {sys.version.split()[0]}, device {device}, float32")
    data = load_data(a.data, device, cfg, a.synthetic)

    if a.command == "bench":
        return benchmark(data, cfg)
    if a.command in ("all", "train"):
        names = a.model if a.command == "train" else \
            list(EXPERIMENTS) + (list(OPTIONAL) if a.with_single else [])
        for n in names:
            if n == "Surrogate":
                train_surrogate(runs, data, cfg)
            else:
                train_one(n, data, cfg, runs)
    if a.command in ("all", "evaluate"):
        evaluate_all(data, cfg, runs, results)
    if a.command in ("all", "nc"):
        cleanse_all(data, cfg, runs, results)
    if a.command in ("all", "report"):
        report(data, runs, results)


if __name__ == "__main__":
    main()
