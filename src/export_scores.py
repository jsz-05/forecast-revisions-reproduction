"""Export scored cases from a completed experiment for data-free numerical replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from case_metrics import distribution_metrics, moirai_metrics, pair_metrics, score_metrics

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base", "moirai-2.0-R-small"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "cached")
    args = parser.parse_args()
    source, dest = args.experiment_root, args.output
    dest.mkdir(parents=True, exist_ok=True)
    arrays, entries = {}, []

    def add(kind, data, filename, path, **options):
        key = f"c{len(entries):04d}"
        for name, value in data.items():
            arrays[key + "_" + name] = value
        entries.append(
            dict(
                key=key, fields=list(data), kind=kind, file=filename, path=path, options=options
            )
        )

    meta = pd.read_csv(source / "data/windows.csv")
    windows = np.load(source / "data/windows.npz")
    rows = np.flatnonzero(meta.scope.eq("test"))
    mm, y = meta.iloc[rows], windows["target"][rows]
    for model in MODELS:
        z = np.load(
            source
            / "results"
            / (
                "replication_moirai2.npz"
                if model == MODELS[-1]
                else f"gap_{model}_test_full.npz"
            )
        )
        assert np.array_equal(rows, z["rows"])
        for ds in ["ETF", "ETTh1", "ETTh2"]:
            ix = mm.dataset.eq(ds).to_numpy()
            m = mm[ix]
            block = 8 if ds == "ETF" else 7
            add(
                "distribution",
                distribution_metrics(z["0"][ix, -1], z["8"][ix, -1], m.scale.to_numpy()),
                "overnight_analysis.json",
                ["primary_distributions", model, ds],
            )
            if model == MODELS[-1]:
                continue
            for gap in [1, 4, 8, 15]:
                for endpoint in ["terminal", "suffix"]:
                    old, new, target = (
                        (z["0"][ix, -1], z[str(gap)][ix, -1], y[ix, 15])
                        if endpoint == "terminal"
                        else (z["0"][ix, gap:], z[str(gap)][ix], y[ix, gap:16])
                    )
                    add(
                        "pair",
                        pair_metrics(old, new, target, m),
                        "gap_analysis.json",
                        [model, ds, str(gap), endpoint],
                        block=block,
                    )
            for mode in ["forward_fill", "median_fill", "fresh", "conventional"] + (
                ["masked_mean", "masked_forward_fill", "neutral_encoding"]
                if model.startswith("moirai")
                else []
            ):
                filename = (
                    "conventional_test.npz"
                    if mode == "conventional"
                    else f"control_{model}_{mode}.npz"
                )
                p = np.load(source / "results" / filename)
                assert np.array_equal(p["rows"], rows)
                add(
                    "pair",
                    pair_metrics(z["0"][ix, -1], p["quantiles"][ix, -1], y[ix, 15], m),
                    "control_analysis.json",
                    [model, ds, mode],
                    block=block,
                )
            for b in [4, 8, 16] if ds == "ETF" else [3, 7, 14]:
                add(
                    "pair",
                    pair_metrics(z["0"][ix, -1], z["8"][ix, -1], y[ix, 15], m),
                    "sensitivity.json",
                    [model, ds, str(b)],
                    block=b,
                    select=["pinball_relative_change", "quantile_drift_width", "alert_flip"],
                )
            for pos, (series, _) in enumerate(m.groupby("series")):
                j = mm.dataset.eq(ds).to_numpy() & mm.series.eq(series).to_numpy()
                add(
                    "pair_series",
                    pair_metrics(z["0"][j, -1], z["8"][j, -1], y[j, 15], mm[j]),
                    "sensitivity.json",
                    [model, ds, "series", pos],
                    block=block,
                    series=series,
                )
        for length, horizon, gap in [(128, 16, 8), (256, 32, 16)]:
            name = f"L{length}_H{horizon}_g{gap}"
            q = np.load(source / "results" / f"overnight_config_{model}_{name}.npz")
            assert np.array_equal(q["rows"], rows)
            cm = mm.copy()
            cm["scale"] = np.maximum(
                1e-8, np.abs(np.diff(windows["context"][rows, -length:], axis=1)).mean(1)
            )
            for ds in ["ETF", "ETTh1", "ETTh2"]:
                ix = cm.dataset.eq(ds).to_numpy()
                block = 8 if ds == "ETF" else 7
                qq = {k: q[k][ix, -1] for k in ["anchor", "native"]}
                add(
                    "scores",
                    score_metrics(qq, y[ix, horizon - 1], cm[ix]),
                    "overnight_analysis.json",
                    ["config", model, name, ds],
                    block=block,
                    merge=True,
                )
                if length == 128:
                    add(
                        "scores",
                        score_metrics(qq, y[ix, horizon - 1], mm[ix]),
                        "overnight_analysis.json",
                        ["config", model, name, ds, "original_256_scale_sensitivity"],
                        block=block,
                        extract=["methods", "native"],
                    )
    for interface, tag in [("gluonts", "moirai2"), ("array", "moirai2_public_array")]:
        z = np.load(source / "results" / f"replication_{tag}.npz")
        assert np.array_equal(z["rows"], rows)
        for ds in ["ETF", "ETTh1", "ETTh2"]:
            ix = mm.dataset.eq(ds).to_numpy()
            for mode in ["8", "forward_fill", "median_fill", "fresh"]:
                add(
                    "moirai",
                    moirai_metrics(z["0"][ix, -1], z[mode][ix, -1], y[ix, 15], mm[ix]),
                    "moirai2_analysis.json",
                    [interface, ds, mode],
                    block=8 if ds == "ETF" else 7,
                )
    am = pd.read_csv(source / "data/air-quality/windows.csv")
    ay = np.load(source / "data/air-quality/windows.npz")["target"][:, 15]
    for model in MODELS:
        z = np.load(source / "results" / f"overnight_air_{model}_L256_H16_g8.npz")
        assert np.array_equal(z["rows"], np.arange(len(am)))
        for subset in ["all", "PM2.5", "PM10"]:
            ix = (
                np.ones(len(am), bool)
                if subset == "all"
                else am.pollutant.eq(subset).to_numpy()
            )
            data = score_metrics(
                {
                    k: z[k][ix, -1]
                    for k in [
                        "anchor",
                        "native",
                        "forward_fill",
                        "median_fill",
                        "fresh",
                        "seasonal",
                    ]
                },
                ay[ix],
                am[ix],
            )
            path = ["air", model, subset]
            add("scores", data, "overnight_analysis.json", path, calendar=True, merge=True)
            for block in [3, 14]:
                add(
                    "scores",
                    data,
                    "overnight_analysis.json",
                    path + ["block_sensitivity", str(block)],
                    calendar=True,
                    block=block,
                    extract=["methods", "native"],
                )
        for series, ids in am.groupby("series").groups.items():
            ix = np.asarray(list(ids))
            add(
                "scores",
                score_metrics(
                    {k: z[k][ix, -1] for k in ["anchor", "native"]}, ay[ix], am.iloc[ix]
                ),
                "overnight_analysis.json",
                ["air", model, "series", series],
                per_series=True,
            )
    # Only model outputs for the fixed ETT illustration channel; no observations.
    z = np.load(source / "results/replication_moirai2.npz")
    ix = (mm.dataset.eq("ETTh1") & mm.series.eq("OT")).to_numpy()
    np.savez_compressed(
        dest / "paired_forecasts.npz",
        rows=rows[ix],
        origin=mm.origin.to_numpy(dtype=str)[ix],
        anchor=z["0"][ix],
        native=z["8"][ix],
    )
    np.savez_compressed(dest / "case_metrics.npz", **arrays)
    (dest / "index.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(
        json.dumps(
            {
                "comparison_records": len(entries),
                "case_metric_arrays": len(arrays),
                "bytes": (dest / "case_metrics.npz").stat().st_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
