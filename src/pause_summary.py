"""Summarize the fixed-target controls and paired changes in forecast loss."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_gaps import pinball
from pause_controls import MODELS, ROOT

LABELS = dict(zip(MODELS, ("Chronos-2", "Chronos-Bolt", "Moirai-1.1", "Moirai-2")))


def scored_cases(study):
    """Combine new differences with the original terminal losses in row order."""
    meta = pd.read_csv(study / "data/windows.csv")
    rows = np.flatnonzero(meta.scope == "test")
    cases = meta.iloc[rows].reset_index(drop=True)
    target = np.load(study / "data/windows.npz")["target"][rows, 15]
    results = study / "results"
    for name in MODELS:
        filename = (
            "replication_moirai2.npz" if name == MODELS[-1] else f"gap_{name}_test_full.npz"
        )
        forecasts = np.load(results / filename)
        controls = np.load(results / f"pause_controls_{name}.npz")
        np.testing.assert_array_equal(forecasts["rows"], rows)
        np.testing.assert_array_equal(controls["rows"], rows)
        anchor = pinball(forecasts["0"][:, -1], target) / cases.scale
        variants = {"": forecasts["8"]}
        if name == "moirai-1.1-R-base":
            adjusted = np.load(results / f"control_{name}_neutral_encoding.npz")
            np.testing.assert_array_equal(adjusted["rows"], rows)
            variants["neutral_"] = adjusted["quantiles"]
        for prefix, forecast in variants.items():
            frame = cases[["dataset", "series", "origin"]].copy()
            frame["model"] = LABELS[name] if not prefix else "Moirai-1.1 adjusted"
            differences = controls[prefix + "request_abs_diff"]
            if differences.shape != (len(rows), 8, 3):
                raise ValueError("Expected eight overlapping steps and three quantiles")
            frame["max_request_diff"] = differences.max(axis=(1, 2))
            for key in ("leading", "trailing", "native"):
                frame[key] = controls[prefix + key]
            frame["loss_change"] = pinball(forecast[:, -1], target) / cases.scale - anchor
            yield frame


def summarize(cases):
    """Rank separately within each series so each half has the same series mix."""
    keys = ["model", "dataset", "series"]
    if cases.duplicated(keys + ["origin"]).any() or cases.isna().any().any():
        raise ValueError("Missing scores or repeated cases")
    cases = cases.sort_values(keys + ["native", "origin"]).copy()
    series = cases.groupby(keys)
    # A date tie-break makes the split reproducible if two revisions match.
    cases["larger"] = series.cumcount() >= series["origin"].transform("size") / 2
    rows = []
    for (model, dataset), group in cases.groupby(["model", "dataset"], sort=False):
        row = dict(
            model=model,
            dataset=dataset,
            cases=len(group),
            max_request_diff=group.max_request_diff.max(),
            max_leading=group.leading.max(),
            leading=group.leading.median(),
            trailing=group.trailing.median(),
            native=group.native.median(),
        )
        for label, part in (("small", group[~group.larger]), ("large", group[group.larger])):
            change = part.loss_change
            row[label + "_n"] = len(change)
            row[label + "_worse"] = (change > 0).mean()
            row[label + "_absolute"] = change.abs().mean()
            row[label + "_net"] = change.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def write_table(summary, destination):
    header = r"""\begin{tabular}{llrrrrrrrr}
\toprule
 & & \multicolumn{2}{c}{Median drift (\%)} & \multicolumn{3}{c}{Smaller revisions} & \multicolumn{3}{c}{Larger revisions} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Model & Data & Front & End & Worse (\%) & Abs. & Net & Worse (\%) & Abs. & Net \\
\midrule"""
    lines = [header]
    for row in summary.itertuples():
        front = "$<0.001$" if row.leading < 1e-5 else f"{100 * row.leading:.1f}"
        name = row.model.replace(" adjusted", r"$^{*}$")
        values = [
            name,
            row.dataset,
            front,
            f"{100 * row.trailing:.1f}",
            f"{100 * row.small_worse:.1f}",
            f"{row.small_absolute:.3f}",
            f"{row.small_net:+.3f}",
            f"{100 * row.large_worse:.1f}",
            f"{row.large_absolute:.3f}",
            f"{row.large_net:+.3f}",
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", type=Path, help="Score fresh runs instead of replaying the cache"
    )
    parser.add_argument("--export", type=Path, help="Save scored cases from a fresh run")
    args = parser.parse_args()
    if args.study:
        cases = pd.concat(scored_cases(args.study), ignore_index=True)
        if args.export:
            args.export.parent.mkdir(parents=True, exist_ok=True)
            cases.to_csv(args.export, index=False)
    else:
        if args.export:
            parser.error("--export requires --study")
        cases = pd.read_csv(ROOT / "cached/pause_scores.csv.gz")
    summary = summarize(cases)
    if not args.study:
        expected = pd.read_csv(ROOT / "cached/pause_reference.csv")
        pd.testing.assert_frame_equal(summary, expected, rtol=1e-10, atol=1e-12)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    summary.to_csv(results / "pause_summary.csv", index=False)
    write_table(summary, ROOT / "output/tables/pause_controls.tex")
    print(f"Checked {len(cases)} paired cases including the adjusted Moirai run.")
    print(
        "Largest absolute difference on the eight shared outputs:",
        summary.max_request_diff.max(),
    )


if __name__ == "__main__":
    main()
