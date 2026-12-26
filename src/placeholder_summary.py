"""Compare Moirai-1.1 placeholders without changing the observation mask."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_gaps import block_indices

ROOT = Path(__file__).resolve().parents[1]
MODEL = "moirai-1.1-R-base"
BLOCKS = {"ETF": 8, "ETTh1": 7, "ETTh2": 7}
VARIANTS = {
    "Zero": ("8", "terminal"),
    "Last reading": ("masked_forward_fill",),
    "Context mean": ("masked_mean",),
    "Zero after scaling": ("neutral_encoding",),
}


def summarize(archive, index, dataset):
    """Keep ordered cases paired and preserve all series within each sampled date."""
    scores = {}
    for label, path in VARIANTS.items():
        key = index[(MODEL, dataset, *path)]
        scores[label] = pd.DataFrame(
            {
                "day": archive[key + "_origin"],
                "drift": archive[key + "_quantile_drift_width"],
                "loss": archive[key + "_pinball_native"],
                "anchor": archive[key + "_pinball_original"],
            }
        )
    default = scores["Zero"]
    rows = []
    for label, frame in scores.items():
        pd.testing.assert_frame_equal(frame[["day", "anchor"]], default[["day", "anchor"]])
        if not np.isfinite(frame[["drift", "loss", "anchor"]]).all().all():
            raise ValueError(f"Nonfinite score in {dataset}, {label}")
        daily = frame.groupby("day").mean()
        rows.append(
            {
                "dataset": dataset,
                "placeholder": label,
                "cases": len(frame),
                "mean_drift_pct": 100 * daily.drift.mean(),
                # Take the median over cases after averaging the three quantile moves.
                "median_drift_pct": 100 * frame.drift.median(),
                "mean_loss": daily.loss.mean(),
                "anchor_loss": daily.anchor.mean(),
            }
        )

    paired = default[["day", "loss"]].copy()
    paired["last"] = scores["Last reading"].loss
    daily = paired.groupby("day").mean()
    draws = block_indices(len(daily), BLOCKS[dataset])
    baseline = daily.loss.to_numpy()
    last = daily["last"].to_numpy()
    reduction = 100 * (1 - last.mean() / baseline.mean())
    samples = 100 * (1 - last[draws].mean(axis=1) / baseline[draws].mean(axis=1))
    low, high = np.quantile(samples, [0.025, 0.975])
    return rows, (reduction, low, high)


def write_table(path, header, rows):
    body = [" & ".join(row) + r" \\" for row in rows]
    path.write_text("\n".join([header, *body, r"\bottomrule", r"\end{tabular}", ""]))


def main(cache, output):
    records = json.loads((cache / "index.json").read_text())
    index = {tuple(r["path"]): r["key"] for r in records if r["kind"] == "pair"}
    rows = []
    reductions = {}
    with np.load(cache / "case_metrics.npz", allow_pickle=False) as archive:
        for dataset in BLOCKS:
            group, reductions[dataset] = summarize(archive, index, dataset)
            rows.extend(group)

    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(output / "placeholders.csv", index=False)
    scores = data.set_index(["dataset", "placeholder"])
    header = r"""\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{2}{c}{Mean drift (\%)} & \multicolumn{2}{c}{Median drift (\%)} & \multicolumn{3}{c}{Mean scaled loss} & Loss reduction (\%) \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}
Dataset & Zero & Last & Zero & Last & Anchor & Zero & Last & Estimate [95\% interval] \\
\midrule"""
    main_rows = []
    for dataset in BLOCKS:
        zero = scores.loc[dataset, "Zero"]
        last = scores.loc[dataset, "Last reading"]
        reduction, lo, hi = reductions[dataset]
        main_rows.append(
            [
                dataset,
                f"{zero.mean_drift_pct:.1f}",
                f"{last.mean_drift_pct:.1f}",
                f"{zero.median_drift_pct:.1f}",
                f"{last.median_drift_pct:.1f}",
                f"{zero.anchor_loss:.3f}",
                f"{zero.mean_loss:.3f}",
                f"{last.mean_loss:.3f}",
                f"{reduction:.1f} [{lo:.1f}, {hi:.1f}]",
            ]
        )
    write_table(tables / "encoding.tex", header, main_rows)

    header = r"""\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Context mean} & \multicolumn{3}{c}{Zero after scaling} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Dataset & Mean $D$ & Median $D$ & Loss & Mean $D$ & Median $D$ & Loss \\
\midrule"""
    extra_rows = []
    for dataset in BLOCKS:
        row = [dataset]
        for label in ["Context mean", "Zero after scaling"]:
            s = scores.loc[dataset, label]
            row.extend(
                [f"{s.mean_drift_pct:.1f}", f"{s.median_drift_pct:.1f}", f"{s.mean_loss:.3f}"]
            )
        extra_rows.append(row)
    write_table(tables / "other_placeholders.tex", header, extra_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cached")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    main(args.cache, args.output)
