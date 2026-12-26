from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze_gaps import MODELS, pair_summary

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "data/windows.csv")
y = np.load(ROOT / "data/windows.npz")["target"]
out = {}
for model in MODELS:
    z = np.load(ROOT / "results" / f"gap_{model}_test_full.npz")
    rows = z["rows"]
    mm = m.iloc[rows]
    out[model] = {}
    for ds in ["ETF", "ETTh1", "ETTh2"]:
        ix = mm.dataset.eq(ds).to_numpy()
        out[model][ds] = {}
        for b in [4, 8, 16] if ds == "ETF" else [3, 7, 14]:
            s = pair_summary(z["0"][ix, -1], z["8"][ix, -1], y[rows][ix, 15], mm[ix], b)
            out[model][ds][str(b)] = {
                k: s[k]
                for k in ["pinball_relative_change", "quantile_drift_width", "alert_flip"]
            }
        per = []
        for name, g in mm[ix].groupby("series"):
            j = mm.series.eq(name).to_numpy() & ix
            s = pair_summary(
                z["0"][j, -1], z["8"][j, -1], y[rows][j, 15], mm[j], 8 if ds == "ETF" else 7
            )
            per.append(
                {
                    "series": name,
                    "pinball_relative_change": s["pinball_relative_change"]["mean"],
                    "drift": s["quantile_drift_width"]["mean"],
                    "coverage_native": s["coverage_native"]["mean"],
                }
            )
        out[model][ds]["series"] = per
(ROOT / "results/sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")
print("Block and series sensitivities saved")
