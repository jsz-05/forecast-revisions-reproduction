"""Exploratory tables and deterministic, quantile-selected paired illustrations."""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/forecast-contracts-mpl")
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from analyze_robustness import MODELS

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "output/tables"
FIG = ROOT / "output/figures"
names = dict(zip(MODELS, ["Chronos-2", "Chronos-Bolt", "Moirai-1.1", "Moirai-2"]))


def table(name, headers, rows, left=2):
    text = "\\begin{tabular}{" + "l" * left + "r" * (len(headers) - left) + "}\n\\toprule\n"
    text += " & ".join(headers) + r" \\" + "\n\\midrule\n"
    text += "\n".join(" & ".join(row) + r" \\" for row in rows)
    (GEN / f"{name}.tex").write_text(text + "\n\\bottomrule\n\\end{tabular}\n")


def pct(x):
    return f"{100 * x:.1f}"


def interval(x):
    return f"[{100 * x[0]:+.1f}, {100 * x[1]:+.1f}]"


def revision_table(results):
    rows = []
    for model in MODELS:
        for ds, v in results["primary_distributions"][model].items():
            rows.append(
                [names[model], ds]
                + [
                    pct(v[k])
                    for k in [
                        "median",
                        "p90",
                        "fraction_gt_10pct",
                        "fraction_gt_50pct",
                        "mean_excluding_narrowest_5pct",
                    ]
                ]
            )
    table(
        "revision_distribution",
        [
            "Model",
            "Dataset",
            "Median $D$",
            "90th pct.",
            "Pr($D>0.1$)",
            "Pr($D>0.5$)",
            "Trimmed mean",
        ],
        rows,
    )


def air_quality_tables(results):
    rows = []
    controls = []
    pollutants = []
    for model in MODELS:
        s = results["air"][model]["all"]
        d = s["revision_distribution"]
        v = s["methods"]["native"]
        rows.append(
            [
                names[model],
                pct(d["median"]),
                pct(d["p90"]),
                pct(d["fraction_gt_10pct"]),
                f"{100 * v['relative_change']:+.1f}",
                interval(v["ci95"]),
            ]
        )
        controls.append(
            [names[model]]
            + [
                f"{s['methods'][k]['loss']:.3f}"
                for k in [
                    "anchor",
                    "native",
                    "forward_fill",
                    "median_fill",
                    "seasonal",
                    "fresh",
                ]
            ]
        )
        for subset in ["PM2.5", "PM10"]:
            v = results["air"][model][subset]
            pollutants.append(
                [
                    names[model],
                    subset,
                    str(v["cases"]),
                    pct(v["revision_distribution"]["median"]),
                    f"{100 * v['methods']['native']['relative_change']:+.1f}",
                    interval(v["methods"]["native"]["ci95"]),
                ]
            )
    table(
        "air",
        ["Model", "Median $D$", "90th pct.", "Pr($D>0.1$)", "Loss change", "95\\% interval"],
        rows,
        left=1,
    )
    table(
        "air_controls",
        ["Model", "Anchor", "Native", "Forward fill", "Median fill", "Seasonal", "Fresh data"],
        controls,
        left=1,
    )
    table(
        "air_pollutants",
        ["Model", "Pollutant", "Cases", "Median $D$", "Loss change", "95\\% interval"],
        pollutants,
    )


def configuration_table(results):
    config_rows = []
    for model in MODELS:
        for ds in ["ETF", "ETTh1", "ETTh2"]:
            row = [names[model], ds]
            for setting in ["L128_H16_g8", "L256_H32_g16"]:
                v = results["config"][model][setting][ds]
                d = v["revision_distribution"]
                m = v["methods"]["native"]
                row.append(f"{pct(d['mean'])} / {pct(d['median'])}")
                mark = (
                    r"$^{\dagger}$"
                    if model == "chronos-bolt-small"
                    and ds == "ETTh2"
                    and setting.startswith("L128")
                    else ""
                )
                row.append(
                    f"{100 * m['relative_change']:+.1f}" + mark + " " + interval(m["ci95"])
                )
            config_rows.append(row)
    header = (
        r"\begin{tabular}{llrrrr}"
        + "\n"
        + r"\toprule"
        + "\n"
        + r" & & \multicolumn{2}{c}{$L=128, H=16, g=8$} & \multicolumn{2}{c}{$L=256, H=32, g=16$} \\"
        + "\n"
        + r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}"
        + "\n"
        + r"Model & Dataset & Mean / median $D$ & Loss change [95\% CI] & Mean / median $D$ & Loss change [95\% CI] \\"
        + "\n"
        + r"\midrule"
        + "\n"
    )
    (GEN / "config.tex").write_text(
        header
        + "\n".join(" & ".join(row) + r" \\" for row in config_rows)
        + "\n"
        + r"\bottomrule"
        + "\n"
        + r"\end{tabular}"
        + "\n"
    )


def plot_examples():
    # Illustrations are selected by distance to median and 90th-percentile D,
    # within a fixed channel, without looking at outcomes or individual losses.
    forecasts = np.load(ROOT / "cached/paired_forecasts.npz")
    origins = forecasts["origin"]
    ids = np.arange(len(origins))
    assert len(ids) == 118
    old = forecasts["anchor"][ids, -1]
    new = forecasts["native"][ids, -1]
    d = np.abs(new - old).mean(1) / (old[:, 2] - old[:, 0])
    selected = [int(ids[np.argmin(np.abs(d - np.quantile(d, q)))]) for q in [0.5, 0.9]]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.10))
    examples = []
    for ax, i, label in zip(axes, selected, ["Near median revision", "Near 90th percentile"]):
        origin = pd.Timestamp(origins[i])
        times = pd.date_range(origin + pd.Timedelta(hours=8), periods=8, freq="h")
        a = forecasts["anchor"][i, 8:]
        n = forecasts["native"][i]
        width = float(a[-1, 2] - a[-1, 0])
        drift = float(abs(n[-1] - a[-1]).mean() / width)
        for q, color, method, style in [
            (a, "#2369a3", "Original", "-"),
            (n, "#ac491b", "After pause", "--"),
        ]:
            ax.fill_between(times, q[:, 0], q[:, 2], color=color, alpha=0.15)
            ax.plot(times, q[:, 1], style, color=color, lw=1.5, label=method)
        ax.set_title(f"{label}  ({100 * drift:.1f}%)", fontsize=9.5)
        ax.set_ylabel("Oil temperature (ETTh1)")
        ax.set_xlabel(f"{origin:%d %b %Y}")
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.scatter(
            [times[-1], times[-1]],
            [a[-1, 1], n[-1, 1]],
            s=15,
            color=["#2369a3", "#ac491b"],
            zorder=3,
        )
        ax.grid(alpha=0.18)
        examples.append(
            {
                "selection": label,
                "row": int(forecasts["rows"][i]),
                "first_forecast": str(origin),
                "last_observation": str(origin - pd.Timedelta(hours=1)),
                "terminal_target": str(times[-1]),
                "D": drift,
                "original_width": width,
            }
        )
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", borderaxespad=0.15)
    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG / "paired_examples.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG / "paired_examples.png", dpi=180, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    (ROOT / "results/paired_examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    print(json.dumps(examples, indent=2))


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    results = json.loads((ROOT / "results/overnight_analysis.json").read_text())
    revision_table(results)
    air_quality_tables(results)
    configuration_table(results)
    plot_examples()


if __name__ == "__main__":
    main()
