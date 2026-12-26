"""Compare each fill rule with the original forecast at step 16."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_gaps import MODELS, pair_summary

ROOT = Path(__file__).resolve().parents[1]


def main():
    windows = pd.read_csv(ROOT / "data/windows.csv")
    targets = np.load(ROOT / "data/windows.npz")["target"]
    result = {}
    for model in MODELS:
        forecasts = np.load(ROOT / "results" / f"gap_{model}_test_full.npz")
        rows = forecasts["rows"]
        test_windows = windows.iloc[rows]
        result[model] = {}
        for dataset in ["ETF", "ETTh1", "ETTh2"]:
            selected = test_windows.dataset.eq(dataset).to_numpy()
            meta = test_windows[selected]
            block = 8 if dataset == "ETF" else 7
            result[model][dataset] = {}
            modes = ["forward_fill", "median_fill", "fresh", "conventional"]
            if model.startswith("moirai"):
                modes.extend(["masked_mean", "masked_forward_fill", "neutral_encoding"])
            for mode in modes:
                filename = (
                    "conventional_test.npz"
                    if mode == "conventional"
                    else f"control_{model}_{mode}.npz"
                )
                pred = np.load(ROOT / "results" / filename)
                assert np.array_equal(rows, pred["rows"])
                summary = pair_summary(
                    forecasts["0"][selected, -1],
                    pred["quantiles"][selected, -1],
                    targets[rows][selected, 15],
                    meta,
                    block,
                )
                result[model][dataset][mode] = summary
                print(
                    model,
                    dataset,
                    mode,
                    round(summary["pinball_native"]["mean"], 4),
                    "vs anchor%",
                    round(100 * summary["pinball_relative_change"]["mean"], 2),
                    flush=True,
                )
    (ROOT / "results/control_analysis.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
