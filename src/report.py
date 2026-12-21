"""Render paper tables and vector figures exclusively from cached experiment data."""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/forecast-contracts-mpl")
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from timeline import timeline
from analyze_gaps import MODELS

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "output/figures"
GEN = ROOT / "output/tables"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
names = dict(zip(MODELS, ["Chronos-2", "Chronos-Bolt", "Moirai-1.1"]))
datasets = ["ETF", "ETTh1", "ETTh2"]
r = json.loads((ROOT / "results/gap_analysis.json").read_text())
c = json.loads((ROOT / "results/control_analysis.json").read_text())
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)
colors = ["#2369a3", "#ca6831", "#41835d"]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def table(name, rows):
    headers = {
        "primary": [
            "Model",
            "Dataset",
            "Drift (\\%)",
            "Loss change (\\%)",
            "95\\% interval",
            "Coverage A",
            "Coverage N",
        ],
        "controls": [
            "Model",
            "Dataset",
            "Anchor",
            "Native",
            "Forward fill",
            "Median fill",
            "Conventional",
            "Fresh data",
        ],
        "width_scores": [
            "Model",
            "Dataset",
            "Width ratio",
            "MAE A",
            "MAE N",
            "Interval score A",
            "Interval score N",
        ],
        "alerts": [
            "Model",
            "Dataset",
            "Anchored alerts (\\%)",
            "Native alerts (\\%)",
            "Flipped (\\%)",
        ],
        "suffix": ["Model", "Dataset", "Drift (\\%)", "Loss change (\\%)", "95\\% interval"],
        "encoding": [
            "Dataset",
            "Anchor",
            "Zero",
            "Context mean",
            "Last reading",
            "Zero after scaling",
        ],
        "oracle": ["Model", "Anchor", "Native"],
        "moirai2": ["Interface", "Dataset", "Drift (\\%)", "Loss change (\\%)", "95\\% interval"],
        "moirai2_controls": [
            "Dataset",
            "Anchor",
            "GluonTS",
            "Array API",
            "Forward fill",
            "Median fill",
            "Fresh data",
        ],
    }
    head = headers[name]
    nleft = (
        2 if name in ["primary", "controls", "width_scores", "alerts", "suffix", "moirai2"] else 1
    )
    start = (
        "\\begin{tabular}{"
        + ("l" * nleft + "r" * (len(head) - nleft))
        + "}\n\\toprule\n"
        + " & ".join(head)
        + r" \\"
        + "\n\\midrule\n"
    )
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    (GEN / f"{name}.tex").write_text(start + body + "\n\\bottomrule\n\\end{tabular}\n")


rows = []
cov = []
ctrl = []
alerts = []
suffix = []
for model in MODELS:
    for ds in datasets:
        s = r[model][ds]["8"]["terminal"]
        p = s["pinball_relative_change"]
        lo, hi = np.array(p["ci95"]) * 100
        rows.append(
            [
                names[model],
                ds,
                f"{s['quantile_drift_width']['mean'] * 100:.1f}",
                f"{p['mean'] * 100:+.1f}",
                f"[{lo:+.1f}, {hi:+.1f}]",
                f"{s['coverage_original']['mean']:.3f}",
                f"{s['coverage_native']['mean']:.3f}",
            ]
        )
        cov.append(
            [
                names[model],
                ds,
                f"{s['width_ratio']['mean']:.2f}",
                f"{s['mae_original']['mean']:.3f}",
                f"{s['mae_native']['mean']:.3f}",
                f"{s['interval_score_original']['mean']:.3f}",
                f"{s['interval_score_native']['mean']:.3f}",
            ]
        )
        ctrl.append(
            [
                names[model],
                ds,
                f"{s['pinball_original']['mean']:.3f}",
                f"{s['pinball_native']['mean']:.3f}",
            ]
            + [
                f"{c[model][ds][mode]['pinball_native']['mean']:.3f}"
                for mode in ["forward_fill", "median_fill", "conventional", "fresh"]
            ]
        )
        alerts.append(
            [names[model], ds]
            + [
                f"{v * 100:.1f}"
                for v in [s["alert_original"], s["alert_native"], s["alert_flip"]["mean"]]
            ]
        )
        s = r[model][ds]["8"]["suffix"]
        p = s["pinball_relative_change"]
        lo, hi = np.array(p["ci95"]) * 100
        suffix.append(
            [
                names[model],
                ds,
                f"{s['quantile_drift_width']['mean'] * 100:.1f}",
                f"{100 * p['mean']:+.1f}",
                f"[{lo:+.1f}, {hi:+.1f}]",
            ]
        )
table("primary", rows)
table("controls", ctrl)
table("width_scores", cov)
table("alerts", alerts)
table("suffix", suffix)
rows = []
for ds in datasets:
    s = r[MODELS[2]][ds]["8"]["terminal"]
    rows.append(
        [ds, f"{s['pinball_original']['mean']:.3f}", f"{s['pinball_native']['mean']:.3f}"]
        + [
            f"{c[MODELS[2]][ds][mode]['pinball_native']['mean']:.3f}"
            for mode in ["masked_mean", "masked_forward_fill", "neutral_encoding"]
        ]
    )
table("encoding", rows)
rows = []
for model in MODELS:
    o = json.loads((ROOT / "results" / f"oracle_{model}.json").read_text())
    lo, hi = o["ci95"]
    rows.append(
        [names[model], f"{o['anchor_expected_pinball']:.3f}", f"{o['native_expected_pinball']:.3f}"]
    )
table("oracle", rows)
follow = json.loads((ROOT / "results/moirai2_analysis.json").read_text())
rows = []
extra = []
for interface, label in [("gluonts", "GluonTS"), ("array", "Array API")]:
    for ds in datasets:
        s = follow[interface][ds]["8"]
        v = s["pinball_relative_change"]
        lo, hi = np.array(v["ci95"]) * 100
        rows.append(
            [
                label,
                ds,
                f"{100 * s['quantile_drift_width']['mean']:.1f}",
                f"{100 * v['mean']:+.1f}",
                f"[{lo:+.1f}, {hi:+.1f}]",
            ]
        )
for ds in datasets:
    s = follow["gluonts"][ds]
    extra.append(
        [
            ds,
            f"{s['8']['pinball_original']['mean']:.3f}",
            f"{s['8']['pinball_native']['mean']:.3f}",
            f"{follow['array'][ds]['8']['pinball_native']['mean']:.3f}",
        ]
        + [
            f"{s[k]['pinball_native']['mean']:.3f}"
            for k in ["forward_fill", "median_fill", "fresh"]
        ]
    )
table("moirai2", rows)
table("moirai2_controls", extra)

save(timeline(), "timeline")

fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.1))
for ax, model in zip(axes, MODELS):
    for ds, color in zip(datasets, colors):
        gs = [0, 1, 4, 8, 15]
        v = [0] + [
            100 * r[model][ds][str(g)]["terminal"]["quantile_drift_width"]["mean"] for g in gs[1:]
        ]
        ax.plot(
            gs, v, ["o-", "s--", "^-."][datasets.index(ds)], color=color, label=ds, ms=3, lw=1.2
        )
    ax.set_title(names[model], fontsize=9)
    ax.set_xlabel("Missing slots")
    ax.set_xticks([0, 4, 8, 15])
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Quantile drift (% of width)")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(w_pad=0.8)
save(fig, "dose")

fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.0))
for ax, model in zip(axes, ["chronos-2", "moirai-1.1-R-base"]):
    z = np.load(ROOT / "cached" / f"phase_{model}.npz")
    for patch, color in zip(([16] if model == "chronos-2" else [8, 16, 32]), colors):
        q = z[f"p{patch}_g0"]
        w = q[:, 2] - q[:, 0]
        v = [100 * (abs(z[f"p{patch}_g{g}"] - q).mean(1) / w).mean() for g in range(25)]
        ax.plot(range(25), v, "o-", ms=2, lw=1, color=color, label=f"Patch {patch}")
    ax.set_title(names[model], fontsize=9)
    ax.set_xlabel("Missing slots")
    ax.set_xticks([0, 8, 16, 24])
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Quantile drift (% of width)")
fig.tight_layout()
save(fig, "phase")
print("Generated nine tables and three figures")
