"""Recompute loss and drift by series and by bootstrap block length."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_gaps import MODELS, pair_summary

ROOT = Path(__file__).resolve().parents[1]


def main():
    windows = pd.read_csv(ROOT / "data/windows.csv")
    targets = np.load(ROOT / "data/windows.npz")["target"]
    out = {}
    for model in MODELS:
        forecasts = np.load(ROOT / "results" / f"gap_{model}_test_full.npz")
        rows = forecasts["rows"]
        test_windows = windows.iloc[rows]
        out[model] = {}
        for dataset in ["ETF", "ETTh1", "ETTh2"]:
            selected = test_windows.dataset.eq(dataset).to_numpy()
            out[model][dataset] = {}
            for block in [4, 8, 16] if dataset == "ETF" else [3, 7, 14]:
                summary = pair_summary(
                    forecasts["0"][selected, -1],
                    forecasts["8"][selected, -1],
                    targets[rows][selected, 15],
                    test_windows[selected],
                    block,
                )
                out[model][dataset][str(block)] = {
                    k: summary[k]
                    for k in ["pinball_relative_change", "quantile_drift_width", "alert_flip"]
                }
            by_series = []
            for name, _ in test_windows[selected].groupby("series"):
                series_rows = test_windows.series.eq(name).to_numpy() & selected
                summary = pair_summary(
                    forecasts["0"][series_rows, -1],
                    forecasts["8"][series_rows, -1],
                    targets[rows][series_rows, 15],
                    test_windows[series_rows],
                    8 if dataset == "ETF" else 7,
                )
                by_series.append(
                    {
                        "series": name,
                        "pinball_relative_change": summary["pinball_relative_change"]["mean"],
                        "drift": summary["quantile_drift_width"]["mean"],
                        "coverage_native": summary["coverage_native"]["mean"],
                    }
                )
            out[model][dataset]["series"] = by_series
    (ROOT / "results/sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Block and series sensitivities saved")


if __name__ == "__main__":
    main()
