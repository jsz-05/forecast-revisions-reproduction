"""Compare Moirai-2 losses under GluonTS and the public array interface."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_gaps import block_indices, describe, pinball

ROOT = Path(__file__).resolve().parents[1]


def main():
    windows = pd.read_csv(ROOT / "data/windows.csv")
    targets = np.load(ROOT / "data/windows.npz")["target"]
    out = {}
    for interface, tag in [("gluonts", "moirai2"), ("array", "moirai2_public_array")]:
        forecasts = np.load(ROOT / "results" / f"replication_{tag}.npz")
        rows = forecasts["rows"]
        test_windows = windows.iloc[rows]
        out[interface] = {}
        for dataset in ["ETF", "ETTh1", "ETTh2"]:
            selected = test_windows.dataset.eq(dataset).to_numpy()
            meta = test_windows[selected]
            out[interface][dataset] = {}
            draws = block_indices(meta.origin.nunique(), 8 if dataset == "ETF" else 7)
            for mode in ["8", "forward_fill", "median_fill", "fresh"]:
                original = forecasts["0"][selected, -1]
                paused = forecasts[mode][selected, -1]
                target = targets[rows][selected, 15]
                scale = meta.scale.to_numpy()
                assert np.isfinite(original).all() and np.isfinite(paused).all()
                old = pinball(original, target) / scale
                new = pinball(paused, target) / scale
                daily = (
                    pd.DataFrame(
                        {"origin": meta.origin.to_numpy(), "original": old, "paused": new}
                    )
                    .groupby("origin", sort=True)
                    .mean()
                )
                original_by_date = daily.original.to_numpy()
                paused_by_date = daily.paused.to_numpy()
                out[interface][dataset][mode] = {
                    "pinball_original": describe(old, meta, draws),
                    "pinball_native": describe(new, meta, draws),
                    "pinball_relative_change": {
                        "mean": float(paused_by_date.mean() / original_by_date.mean() - 1),
                        "ci95": np.quantile(
                            paused_by_date[draws].mean(1) / original_by_date[draws].mean(1) - 1,
                            [0.025, 0.975],
                        ).tolist(),
                    },
                    "quantile_drift_context_scale": describe(
                        abs(paused - original).mean(1) / scale, meta, draws
                    ),
                    "quantile_drift_width": describe(
                        abs(paused - original).mean(1) / (original[:, 2] - original[:, 0]),
                        meta,
                        draws,
                    ),
                    "outer_crossings_original": int((original[:, 2] <= original[:, 0]).sum()),
                    "outer_crossings_native": int((paused[:, 2] < paused[:, 0]).sum()),
                    "cases": len(meta),
                }
            summary = out[interface][dataset]["8"]
            print(
                interface,
                dataset,
                "loss%",
                100 * summary["pinball_relative_change"]["mean"],
                "CI",
                np.array(summary["pinball_relative_change"]["ci95"]) * 100,
                "crossings",
                summary["outer_crossings_original"],
                summary["outer_crossings_native"],
                flush=True,
            )
    (ROOT / "results/moirai2_analysis.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
