"""Replay all exploratory breadth checks and primary case-distribution summaries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_gaps import block_indices, pinball

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base", "moirai-2.0-R-small"]


def distribution(old, new, scale):
    width = old[:, 2] - old[:, 0]
    delta = np.abs(new - old).mean(1)
    valid = width > 0
    d = delta[valid] / width[valid]
    standardized_width = width[valid] / scale[valid]
    cutoff = np.quantile(standardized_width, 0.05)
    return {
        "cases": len(width),
        "nonpositive_anchor_widths": int((~valid).sum()),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "p90": float(np.quantile(d, 0.9)),
        "fraction_gt_10pct": float((d > 0.1).mean()),
        "fraction_gt_50pct": float((d > 0.5).mean()),
        "mean_excluding_narrowest_5pct": float(d[standardized_width >= cutoff].mean()),
        "median_change_observed_scale": float(np.median(delta / scale)),
        "anchor_crossings": int((np.diff(old, axis=1) < 0).any(1).sum()),
        "native_crossings": int((np.diff(new, axis=1) < 0).any(1).sum()),
    }


def scores(q, y, meta, calendar=False, block=7):
    scale = meta.scale.to_numpy()
    loss = {k: pinball(v, y) / scale for k, v in q.items()}
    frame = (
        pd.DataFrame(loss, index=pd.to_datetime(meta.origin.to_numpy())).groupby(level=0).mean()
    )
    observed_dates = len(frame)
    if calendar:
        frame = frame.reindex(pd.date_range("2016-01-01", "2016-12-31", freq="D"))
    indices = block_indices(len(frame), block)
    a = frame["anchor"].to_numpy()
    out = {
        "cases": len(meta),
        "observed_dates": observed_dates,
        "block_length": block,
        "scale_floor_cases": int((scale <= 1.000001e-8).sum()),
        "bootstrap_axis": "calendar_days_2016" if calendar else "retained_origins",
        "anchor_loss": float(np.nanmean(a)),
        "methods": {},
    }
    for method in q:
        b = frame[method].to_numpy()
        relative = np.nanmean(b[indices], axis=1) / np.nanmean(a[indices], axis=1) - 1
        assert np.isfinite(relative).all()
        out["methods"][method] = {
            "loss": float(np.nanmean(b)),
            "relative_change": float(np.nanmean(b) / np.nanmean(a) - 1),
            "ci95": np.quantile(relative, [0.025, 0.975]).tolist(),
        }
    out["revision_distribution"] = distribution(q["anchor"], q["native"], scale)
    return out


def main():
    meta = pd.read_csv(ROOT / "data/windows.csv")
    data = np.load(ROOT / "data/windows.npz")
    rows = np.flatnonzero(meta.scope.eq("test"))
    result = {
        "primary_distributions": {},
        "air": {},
        "config": {},
        "interpretation": "Exploratory follow-ups. Case distribution is pooled; losses average available series within dates.",
    }
    for model in MODELS:
        filename = (
            "replication_moirai2.npz" if model == MODELS[-1] else f"gap_{model}_test_full.npz"
        )
        z = np.load(ROOT / "results" / filename)
        assert np.array_equal(z["rows"], rows)
        result["primary_distributions"][model] = {}
        for ds in ["ETF", "ETTh1", "ETTh2"]:
            ix = meta.iloc[rows].dataset.eq(ds).to_numpy()
            result["primary_distributions"][model][ds] = distribution(
                z["0"][ix, -1], z["8"][ix, -1], meta.iloc[rows].scale.to_numpy()[ix]
            )
        result["config"][model] = {}
        for length, horizon, gap in [(128, 16, 8), (256, 32, 16)]:
            z = np.load(
                ROOT / "results" / f"overnight_config_{model}_L{length}_H{horizon}_g{gap}.npz"
            )
            assert np.array_equal(z["rows"], rows)
            mm = meta.iloc[rows].copy()
            mm["scale"] = np.maximum(
                1e-8, np.abs(np.diff(data["context"][rows, -length:], axis=1)).mean(1)
            )
            key = f"L{length}_H{horizon}_g{gap}"
            result["config"][model][key] = {}
            for ds in ["ETF", "ETTh1", "ETTh2"]:
                ix = mm.dataset.eq(ds).to_numpy()
                qq = {method: z[method][ix, -1] for method in ["anchor", "native"]}
                cell = scores(
                    qq,
                    data["target"][rows][ix, horizon - 1],
                    mm[ix],
                    block=8 if ds == "ETF" else 7,
                )
                if length == 128:
                    # Report the declared scale first. Four constant contexts activate
                    # its floor, so retain a separate common-256-context-scale check.
                    common = mm[ix].copy()
                    common["scale"] = meta.iloc[rows].scale.to_numpy()[ix]
                    cell["original_256_scale_sensitivity"] = scores(
                        qq,
                        data["target"][rows][ix, horizon - 1],
                        common,
                        block=8 if ds == "ETF" else 7,
                    )["methods"]["native"]
                result["config"][model][key][ds] = cell
    am = pd.read_csv(ROOT / "data/air-quality/windows.csv")
    ad = np.load(ROOT / "data/air-quality/windows.npz")
    for model in MODELS:
        z = np.load(ROOT / "results" / f"overnight_air_{model}_L256_H16_g8.npz")
        assert np.array_equal(z["rows"], np.arange(len(am)))
        result["air"][model] = {}
        methods = ["anchor", "native", "forward_fill", "median_fill", "fresh", "seasonal"]
        for subset in ["all", "PM2.5", "PM10"]:
            ix = (
                np.ones(len(am), bool)
                if subset == "all"
                else am.pollutant.eq(subset).to_numpy()
            )
            q = {k: z[k][ix, -1] for k in methods}
            cell = scores(q, ad["target"][ix, 15], am[ix], calendar=True)
            cell["block_sensitivity"] = {
                str(block): scores(q, ad["target"][ix, 15], am[ix], calendar=True, block=block)[
                    "methods"
                ]["native"]
                for block in [3, 14]
            }
            result["air"][model][subset] = cell
        stations = {}
        for series, ids in am.groupby("series").groups.items():
            ix = np.asarray(list(ids))
            q = {k: z[k][ix, -1] for k in ["anchor", "native"]}
            scale = am.iloc[ix].scale.to_numpy()
            a, b = [pinball(q[k], ad["target"][ix, 15]) / scale for k in ["anchor", "native"]]
            stations[series] = {
                "cases": len(ix),
                "anchor_loss": float(a.mean()),
                "native_loss": float(b.mean()),
                "relative_change": float(b.mean() / a.mean() - 1),
                "revision_distribution": distribution(q["anchor"], q["native"], scale),
            }
        result["air"][model]["series"] = stations
    dest = ROOT / "results/overnight_analysis.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    for model in MODELS:
        s = result["air"][model]["all"]
        print(
            model,
            "AIR",
            "D median/p90",
            np.round(
                np.array(
                    [s["revision_distribution"]["median"], s["revision_distribution"]["p90"]]
                )
                * 100,
                1,
            ),
            "loss%",
            round(100 * s["methods"]["native"]["relative_change"], 1),
            "CI",
            np.round(np.array(s["methods"]["native"]["ci95"]) * 100, 1),
        )
        for setting, datasets in result["config"][model].items():
            print(
                model,
                setting,
                [
                    (
                        ds,
                        round(100 * v["revision_distribution"]["mean"], 1),
                        round(100 * v["methods"]["native"]["relative_change"], 1),
                    )
                    for ds, v in datasets.items()
                ],
            )


if __name__ == "__main__":
    main()
