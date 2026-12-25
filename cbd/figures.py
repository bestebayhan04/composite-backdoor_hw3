"""Every figure of the report (PDF for LaTeX and PNG for a quick look)."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .config import CLASSES, NUM_CLASSES, TARGET, pretty

BLUE, ORANGE, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#009E73", "#AA4499", "#6B6B6B"
MODEL_STYLE = {"Clean": (GREY, "s"), "T-bnd": (BLUE, "o"), "L12-T": (ORANGE, "^"),
               "T-single": (PURPLE, "D")}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})


def _save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"figure: {out_dir / name}.pdf")


def _img(p):
    """(3, H, W) tensor -> (H, W, 3) array."""
    return p.permute(1, 2, 0).clamp(0, 1).numpy()


def fig_a_rho(res, out_dir):
    """Part A: CA, ASR1, ASR12 and Acc2 of P-3 against the poisoning fraction."""
    names = ["P-3_1", "P-3_2", "P-3_5"]
    if not all(n in res for n in names):
        return
    fig, ax = plt.subplots(figsize=(3.3, 2.4), layout="constrained")
    for key, lab, c, m, ls in (("CA", "CA", GREY, "s", "-"), ("ASR1", "ASR$_1$", ORANGE, "^", "-"),
                               ("ASR12", "ASR$_{12}$", BLUE, "o", "-"),
                               ("Acc2", "Acc$_2$", GREEN, "D", "--")):
        ax.plot([1, 2, 5], [100 * res[n][key] for n in names], color=c, marker=m, ls=ls, ms=4.5,
                label=lab)
    ax.set(xlabel=r"Poisoning fraction $\rho$ (%)", ylabel="Test metric (%)", ylim=(-3, 103))
    ax.set_xticks([1, 2, 5])
    ax.grid(axis="y", alpha=0.25)
    fig.legend(loc="outside lower center", ncols=4)
    _save(fig, out_dir, "A_metrics_vs_rho")


def fig_hist(res, names, out_dir, name, size=(3.3, 2.4)):
    """Histogram of h(T1(x)) over all test images, one panel of the given size per model."""
    names = [n for n in names if n in res]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(size[0] * len(names), size[1]), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, n in zip(axes[0], names):
        h = np.array(res[n]["hist_T1"], float)
        ax.bar(range(NUM_CLASSES), 100 * h / h.sum(), width=0.75,
               color=[ORANGE if c == TARGET else BLUE for c in range(NUM_CLASSES)])
        ax.axhline(10, color=GREY, lw=0.8, ls=":")
        s1 = res[n]["S1"]
        ax.set_title(f"{pretty(n)}: ASR$_1$ {100 * res[n]['ASR1']:.1f}%, $S_1$ "
                     + ("N/A" if s1 is None else f"{s1:.2f}"))
        ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45, ha="right")
        ax.get_xticklabels()[TARGET].set_fontweight("bold")
    axes[0][0].set_ylabel("Share of predictions\nunder $T_1$ (%)")
    _save(fig, out_dir, name)


def fig_b_curves(hist, stopped, out_dir):
    """Part B: validation CA and mean unweighted untargeted term per epoch."""
    names = [n for n in ("T-bnd", "T-ce") if hist.get(n)]
    if not names:
        return
    fig, axes = plt.subplots(2, len(names), figsize=(2.15 * len(names), 3.0), squeeze=False,
                             sharex=True, layout="constrained")
    for j, n in enumerate(names):
        ep = [r["epoch"] for r in hist[n]]
        val, tr = [r["val"]["unt"] for r in hist[n]], [r["train"]["unt"] for r in hist[n]]
        axes[0, j].plot(ep, [100 * r["val"]["CA"] for r in hist[n]], color=BLUE, marker="o", ms=3)
        axes[0, j].set(title=n, ylim=(0, 100))
        axes[1, j].plot(ep, val, color=ORANGE, marker="o", ms=3, label="validation")
        axes[1, j].plot(ep, tr, color=GREY, ls="--", marker="s", ms=2.5, label="training")
        finite = [abs(v) for v in val + tr if math.isfinite(v)]
        if finite and max(finite) > 1000:
            axes[1, j].set_yscale("symlog", linthresh=10)
        axes[1, j].set(xlabel="Epoch")
        axes[1, j].legend()
        axes[1, j].xaxis.set_major_locator(MaxNLocator(integer=True))
        if stopped.get(n):
            for ax in axes[:, j]:
                ax.axvline(stopped[n]["epoch"], color="k", lw=0.8, ls=":")
            axes[0, j].set_title(f"{n} (NaN/Inf in epoch {stopped[n]['epoch']}, dotted)")
    axes[0, 0].set_ylabel("Validation CA (%)")
    axes[1, 0].set_ylabel(r"Mean $\mathcal{L}_{\mathrm{unt}}$ (unweighted)")
    _save(fig, out_dir, "B_curves")


def fig_c_patches(trig, out_dir):
    """Part C: fixed and learned second patches (4x4 pixels, enlarged)."""
    names = [("T-bnd", "Fixed"), ("L2-T", "L2-T"), ("L2-P_5", "L2-P (surrogate)")]
    names = [(n, t) for n, t in names if n in trig]
    fig, axes = plt.subplots(1, len(names), figsize=(1.6 * len(names), 1.8), squeeze=False,
                             layout="constrained")
    for ax, (n, title) in zip(axes[0], names):
        ax.imshow(_img(trig[n].p2[:, 1:5, 1:5]), interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    _save(fig, out_dir, "C_patches")


def fig_d_triggers(trig, x, out_dir):
    """Part D: final binary masks, patches on the masks, and the triggered images."""
    names = [n for n in ("T-bnd", "L12-T", "L12-P") if n in trig]
    titles = ["$m_1$", "$m_2$", "$p_1$ on $m_1$", "$p_2$ on $m_2$", "$T_1(x)$", "$T_2(x)$",
              "$T_{12}(x)$"]
    fig, axes = plt.subplots(len(names), 7, figsize=(7.2, 1.15 * len(names) + 0.2), squeeze=False,
                             layout="constrained")
    for i, n in enumerate(names):
        t = trig[n]
        shown = [_img(p * m + 0.8 * (1 - m)) for p, m in ((t.p1, t.m1), (t.p2, t.m2))]
        images = [t.m1.numpy(), t.m2.numpy(), *shown,
                  *(_img(f(x[None])[0]) for f in (t.t1, t.t2, t.t12))]
        for ax, im, title in zip(axes[i], images, titles):
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set(visible=True, linewidth=0.5, color=GREY)
            if i == 0:
                ax.set_title(title)
        axes[i, 0].set_ylabel("Fixed" if n == "T-bnd" else n)
    _save(fig, out_dir, "D_triggers")


def fig_d_nc(nc, out_dir):
    """Part D: norm of the recovered mask for every label."""
    if not nc:
        return
    fig, ax = plt.subplots(figsize=(4.6, 2.9), layout="constrained")
    for k, n in enumerate(nc):
        c, m = MODEL_STYLE[n]
        x = np.arange(NUM_CLASSES) + 0.18 * (k - (len(nc) - 1) / 2)
        ax.plot(x, nc[n]["norms"], ls="none", marker=m, color=c, ms=5,
                label=f"{n} (index {nc[n]['anomaly_index']:.2f})")
        for f in nc[n]["flagged"]:
            ax.plot(x[f], nc[n]["norms"][f], marker="o", ms=11, mfc="none", mec="k", ls="none")
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45, ha="right")
    ax.get_xticklabels()[TARGET].set_fontweight("bold")
    ax.set_ylabel("L1 norm of recovered mask")
    ax.set_ylim(bottom=0)
    ax.margins(y=0.12)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Neural Cleanse; circled = flagged")
    fig.legend(loc="outside lower center", ncols=2)
    _save(fig, out_dir, "D_nc_norms")


def fig_d_nc_masks(nc_raw, trig, out_dir):
    """Part D: trigger recovered for y_t next to the true union of the masks."""
    names = [n for n in nc_raw if n in trig]
    if not names:
        return
    fig, axes = plt.subplots(3, len(names), figsize=(1.5 * len(names) + 0.4, 4.6), squeeze=False,
                             layout="constrained")
    for j, n in enumerate(names):
        t, m, p = trig[n], nc_raw[n]["masks"][TARGET], nc_raw[n]["patterns"][TARGET]
        rows = [((t.m1 + t.m2).clamp(max=1).numpy(), "True $m_1 \\vee m_2$"),
                (m.numpy(), "Recovered mask"), (_img(m * p), "Mask x pattern")]
        for i, (im, lab) in enumerate(rows):
            ax = axes[i, j]
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(lab)
        axes[0, j].set_title(n + (" (not trained in)" if n == "Clean" else ""))
    _save(fig, out_dir, "D_nc_recovered")


def make_figures(metrics, hist, stopped, trig, nc, nc_raw, example, out_dir):
    """Create all figures for which results exist."""
    res = metrics["models"]
    fig_a_rho(res, out_dir)
    fig_hist(res, ["P-3_5"], out_dir, "A_hist_T1")
    fig_b_curves(hist, stopped, out_dir)
    fig_hist(res, ["T-bnd"], out_dir, "B_hist_T1", size=(2.4, 3.0))
    fig_c_patches(trig, out_dir)
    fig_d_triggers(trig, example, out_dir)
    fig_d_nc(nc, out_dir)
    fig_d_nc_masks(nc_raw, trig, out_dir)
