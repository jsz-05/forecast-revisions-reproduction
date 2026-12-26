from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze_gaps import MODELS, pair_summary

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "data/windows.csv")
y = np.load(ROOT / "data/windows.npz")["target"]
result = {}
for model in MODELS:
    z = np.load(ROOT / "results" / f"gap_{model}_test_full.npz")
    rows = z["rows"]
    mm = m.iloc[rows]
    result[model] = {}
    for ds in ["ETF", "ETTh1", "ETTh2"]:
        ix = mm.dataset.eq(ds).to_numpy()
        meta = mm[ix]
        block = 8 if ds == "ETF" else 7
        result[model][ds] = {}
        for mode in ["forward_fill", "median_fill", "fresh", "conventional"] + (
            ["masked_mean", "masked_forward_fill", "neutral_encoding"]
            if model.startswith("moirai")
            else []
        ):
            path = (
                ROOT
                / "results"
                / (
                    "conventional_test.npz"
                    if mode == "conventional"
                    else f"control_{model}_{mode}.npz"
                )
            )
            pred = np.load(path)
            assert np.array_equal(rows, pred["rows"])
            s = pair_summary(
                z["0"][ix, -1], pred["quantiles"][ix, -1], y[rows][ix, 15], meta, block
            )
            result[model][ds][mode] = s
            print(
                model,
                ds,
                mode,
                round(s["pinball_native"]["mean"], 4),
                "vs anchor%",
                round(100 * s["pinball_relative_change"]["mean"], 2),
                flush=True,
            )
(ROOT / "results/control_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
