"""Every table of the report, as Markdown, CSV and LaTeX, from results/*.json."""
import csv

from .config import ALL, CLASSES, MAIN_ROWS, pretty

METRICS = ["CA", "ASR1", "ASR12", "Acc2", "Agr2", "S1"]
DIAG = ["leak1", "leak2", "gain2"]


def _fmt(key, v):
    """Percentages with two decimals, S1 with three, N/A for an empty error set."""
    if v is None:
        return "N/A"
    return f"{v:.3f}" if key == "S1" else f"{100 * v:.2f}"


def write_table(out_dir, name, header, rows):
    """Write one table in three formats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [[str(c) for c in r] for r in rows]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (out_dir / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)

    def esc(s):
        for ch in "%_&#":
            s = s.replace(ch, "\\" + ch)
        return s
    tex = [r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\hline",
           " & ".join(map(esc, header)) + r" \\", r"\hline"]
    tex += [" & ".join(map(esc, r)) + r" \\" for r in rows] + [r"\hline", r"\end{tabular}"]
    (out_dir / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"\n{name}\n" + "\n".join(md))


def _metric_rows(res, names):
    return [[pretty(n)] + [_fmt(k, res[n][k]) for k in METRICS + DIAG]
            for n in names if n in res]


def tuning_table(tuning: dict, out_dir):
    """Validation search over the attack weights (mean of the last five epochs)."""
    keys = ["CA", "ASR1", "ASR12", "Acc2", "leak1", "leak2"]
    write_table(out_dir, "B_tuning", ["Setting", "w1", "w12", "w2"] + keys
                + ["Constraints met", "Selected"],
                [[r["label"], r["w_t1"], r["w_t12"], r["w_t2"]]
                 + [_fmt(k, r[k]) for k in keys]
                 + ["yes" if r["valid"] else "no", "x" if r["label"] == tuning["selected"] else ""]
                 for r in tuning["candidates"]])


def make_tables(metrics: dict, hist: dict, nc: dict, out_dir):
    """Create all tables for which results exist."""
    res, head = metrics["models"], ["Model"] + METRICS + DIAG
    write_table(out_dir, "main", head, _metric_rows(res, MAIN_ROWS + ["T-single"]))
    write_table(out_dir, "A_metrics", head,
                _metric_rows(res, ["Clean", "P-3_1", "P-3_2", "P-3_5", "P-2"]))
    write_table(out_dir, "C_metrics", head,
                _metric_rows(res, ["T-bnd", "L2-T", "P-3_1", "L2-P_1", "P-3_5", "L2-P_5"]))
    rows = [[*r, res[n]["epoch"], "-" if not res[n]["stopped"] else res[n]["stopped"]["epoch"]]
            for n, r in zip([n for n in ("P-3_5", "T-bnd", "T-ce") if n in res],
                            _metric_rows(res, ["P-3_5", "T-bnd", "T-ce"]))]
    write_table(out_dir, "B_metrics", head + ["Checkpoint epoch", "Stopped in epoch"], rows)

    rows = []
    for n in ("P-3_1", "P-3_2", "P-3_5", "L2-P_1", "L2-P_5", "L12-P"):
        if n in hist and n in res and len(hist[n]) >= 10:
            a = [100 * r["val"]["ASR1"] for r in hist[n]]
            half, late = a[len(a) // 2:], a[-5:]
            rows.append([pretty(n), f"{min(half):.1f}-{max(half):.1f}",
                         f"{min(late):.1f}-{max(late):.1f}", f"{sum(late) / 5:.1f}",
                         _fmt("ASR1", res[n]["ASR1"])])
    write_table(out_dir, "A_asr1_variation", ["Model", "Validation, second half (range)",
                "Validation, last 5 epochs (range)", "Last 5 epochs (mean)", "Test"], rows)

    rows = []
    for n, r in res.items():
        if r.get("poison"):
            p = r["poison"]
            rows.append([pretty(n)] + [p[k] for k in p if k.startswith("G")]
                        + [p["poisoned"], f"{100 * p['actual_rho']:.2f}"])
    if rows:
        write_table(out_dir, "A_groups", ["Model", "G1 (T1, wrong label)", "G12 (T12, y_t)",
                                          "G2 (T2, true label)", "Poisoned", "Actual rho (%)"], rows)

    keys = ["ASR12", "Acc2", "Agr2", "leak2", "ASR1", "leak1"]
    if metrics.get("on_clean"):
        write_table(out_dir, "C_triggers_on_clean", ["Trigger from"] + keys + ["Clean: h(x) = y_t"],
                    [[pretty(n)] + [_fmt(k, r[k]) for k in keys + ["clean_to_target"]]
                     for n, r in metrics["on_clean"].items()])
    if metrics.get("transfer"):
        write_table(out_dir, "C_transfer", ["Trigger", "Evaluated on", "CA"] + keys + ["gain2"],
                    [[t["trigger"], t["model"]] + [_fmt(k, t[k]) for k in ["CA"] + keys + ["gain2"]]
                     for t in metrics["transfer"]])

    rows = [[pretty(n)] + [res[n]["areas"][k] for k in ("m1", "m2", "and", "or", "m1_only")]
            for n in ("T-bnd", "L12-T", "L12-P") if n in res]
    write_table(out_dir, "D_masks", ["Model", "|m1|", "|m2|", "|m1 ^ m2|", "|m1 v m2|",
                                     "|m1 \\ m2|"], rows)
    if nc:
        names = list(nc)
        rows = [[f"{c} ({CLASSES[c]})"] + [f"{nc[n]['norms'][c]:.2f} [{nc[n]['index_per_label'][c]:.2f}]"
                                           + ("" if nc[n]["reached"][c] else " *") for n in names]
                for c in range(10)]
        rows.append(["Anomaly index (smallest norm)"] + [f"{nc[n]['anomaly_index']:.2f}" for n in names])
        rows.append(["Flagged labels"] + [", ".join(map(str, nc[n]["flagged"])) or "none" for n in names])
        write_table(out_dir, "D_nc", ["Label: L1 norm [index]"] + [pretty(n) for n in names], rows)
        write_table(out_dir, "D_nc_index", ["Model"] + [str(c) for c in range(10)] + ["Median", "MAD"],
                    [[pretty(n)] + [f"{v:.2f}" for v in nc[n]["index_per_label"]]
                     + [f"{nc[n]['median']:.1f}", f"{nc[n]['mad']:.2f}"] for n in names])
        cmp_keys = ["l1_recovered", "area_true", "iou_union", "iou_m1", "iou_m2",
                    "mask_mass_on_union", "asr_recovered", "asr_true"]
        write_table(out_dir, "D_nc_vs_T12", ["Model"] + cmp_keys,
                    [[pretty(n)] + [round(nc[n]["target_vs_T12"][k], 3) for k in cmp_keys]
                     for n in names])


assert set(MAIN_ROWS) <= set(ALL)
