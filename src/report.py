"""Render paper tables and vector figures exclusively from cached experiment data."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/forecast-contracts-mpl")

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_gaps import MODELS
from timeline import timeline

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "output/figures"
GEN = ROOT / "output/tables"
names = dict(zip(MODELS, ["Chronos-2", "Chronos-Bolt", "Moirai-1.1"]))
datasets = ["ETF", "ETTh1", "ETTh2"]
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
            "Mean drift (\\%)",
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
        "suffix": [
            "Model",
            "Dataset",
            "Mean drift (\\%)",
            "Loss change (\\%)",
            "95\\% interval",
        ],
        "oracle": ["Model", "Anchor", "Native"],
        "moirai2": [
            "Interface",
            "Dataset",
            "Mean drift (\\%)",
            "Loss change (\\%)",
            "95\\% interval",
        ],
        "moirai2_controls": [
            "Dataset",
            "Anchor",
            "GluonTS",
            "Uncorrected array API",
            "Forward fill",
            "Median fill",
            "Fresh data",
        ],
    }
    head = headers[name]
    nleft = (
        2
        if name in ["primary", "controls", "width_scores", "alerts", "suffix", "moirai2"]
        else 1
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


def primary_tables(gaps, controls):
    rows = []
    interval_rows = []
    control_rows = []
    alerts = []
    suffix = []
    for model in MODELS:
        for dataset in datasets:
            scores = gaps[model][dataset]["8"]["terminal"]
            change = scores["pinball_relative_change"]
            lo, hi = np.array(change["ci95"]) * 100
            rows.append(
                [
                    names[model],
                    dataset,
                    f"{scores['quantile_drift_width']['mean'] * 100:.1f}",
                    f"{change['mean'] * 100:+.1f}",
                    f"[{lo:+.1f}, {hi:+.1f}]",
                    f"{scores['coverage_original']['mean']:.3f}",
                    f"{scores['coverage_native']['mean']:.3f}",
                ]
            )
            interval_rows.append(
                [
                    names[model],
                    dataset,
                    f"{scores['width_ratio']['mean']:.2f}",
                    f"{scores['mae_original']['mean']:.3f}",
                    f"{scores['mae_native']['mean']:.3f}",
                    f"{scores['interval_score_original']['mean']:.3f}",
                    f"{scores['interval_score_native']['mean']:.3f}",
                ]
            )
            control_rows.append(
                [
                    names[model],
                    dataset,
                    f"{scores['pinball_original']['mean']:.3f}",
                    f"{scores['pinball_native']['mean']:.3f}",
                ]
                + [
                    f"{controls[model][dataset][mode]['pinball_native']['mean']:.3f}"
                    for mode in ["forward_fill", "median_fill", "conventional", "fresh"]
                ]
            )
            alerts.append(
                [names[model], dataset]
                + [
                    f"{v * 100:.1f}"
                    for v in [
                        scores["alert_original"],
                        scores["alert_native"],
                        scores["alert_flip"]["mean"],
                    ]
                ]
            )
            scores = gaps[model][dataset]["8"]["suffix"]
            change = scores["pinball_relative_change"]
            lo, hi = np.array(change["ci95"]) * 100
            suffix.append(
                [
                    names[model],
                    dataset,
                    f"{scores['quantile_drift_width']['mean'] * 100:.1f}",
                    f"{100 * change['mean']:+.1f}",
                    f"[{lo:+.1f}, {hi:+.1f}]",
                ]
            )
    table("primary", rows)
    table("controls", control_rows)
    table("width_scores", interval_rows)
    table("alerts", alerts)
    table("suffix", suffix)


def gaussian_table():
    rows = []
    for model in MODELS:
        scores = json.loads((ROOT / "results" / f"oracle_{model}.json").read_text())
        rows.append(
            [
                names[model],
                f"{scores['anchor_expected_pinball']:.3f}",
                f"{scores['native_expected_pinball']:.3f}",
            ]
        )
    table("oracle", rows)


def interface_tables():
    scores = json.loads((ROOT / "results/moirai2_analysis.json").read_text())
    rows = []
    control_rows = []
    for interface, label in [("gluonts", "GluonTS"), ("array", "Uncorrected array API")]:
        for dataset in datasets:
            s = scores[interface][dataset]["8"]
            v = s["pinball_relative_change"]
            lo, hi = np.array(v["ci95"]) * 100
            rows.append(
                [
                    label,
                    dataset,
                    f"{100 * s['quantile_drift_width']['mean']:.1f}",
                    f"{100 * v['mean']:+.1f}",
                    f"[{lo:+.1f}, {hi:+.1f}]",
                ]
            )
    for dataset in datasets:
        s = scores["gluonts"][dataset]
        control_rows.append(
            [
                dataset,
                f"{s['8']['pinball_original']['mean']:.3f}",
                f"{s['8']['pinball_native']['mean']:.3f}",
                f"{scores['array'][dataset]['8']['pinball_native']['mean']:.3f}",
            ]
            + [
                f"{s[k]['pinball_native']['mean']:.3f}"
                for k in ["forward_fill", "median_fill", "fresh"]
            ]
        )
    table("moirai2", rows)
    table("moirai2_controls", control_rows)


def plot_pause_lengths(gaps):
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.1))
    for ax, model in zip(axes, MODELS):
        for ds, color in zip(datasets, colors):
            gs = [0, 1, 4, 8, 15]
            v = [0] + [
                100 * gaps[model][ds][str(g)]["terminal"]["quantile_drift_width"]["mean"]
                for g in gs[1:]
            ]
            ax.plot(
                gs,
                v,
                ["o-", "s--", "^-."][datasets.index(ds)],
                color=color,
                label=ds,
                ms=3,
                lw=1.2,
            )
        ax.set_title(names[model], fontsize=9)
        ax.set_xlabel("Missing slots")
        ax.set_xticks([0, 4, 8, 15])
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Quantile drift (% of width)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "dose")


def plot_patch_sizes():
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


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    gaps = json.loads((ROOT / "results/gap_analysis.json").read_text())
    controls = json.loads((ROOT / "results/control_analysis.json").read_text())

    primary_tables(gaps, controls)
    gaussian_table()
    interface_tables()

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
    save(timeline(), "timeline")
    plot_pause_lengths(gaps)
    plot_patch_sizes()


if __name__ == "__main__":
    main()
