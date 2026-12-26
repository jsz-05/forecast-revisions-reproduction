from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze_gaps import pinball, describe, block_indices

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "data/windows.csv")
y = np.load(ROOT / "data/windows.npz")["target"]
out = {}
for interface, tag in [("gluonts", "moirai2"), ("array", "moirai2_public_array")]:
    z = np.load(ROOT / "results" / f"replication_{tag}.npz")
    rows = z["rows"]
    mm = m.iloc[rows]
    out[interface] = {}
    for ds in ["ETF", "ETTh1", "ETTh2"]:
        ix = mm.dataset.eq(ds).to_numpy()
        meta = mm[ix]
        out[interface][ds] = {}
        inds = block_indices(meta.origin.nunique(), 8 if ds == "ETF" else 7)
        for mode in ["8", "forward_fill", "median_fill", "fresh"]:
            a = z["0"][ix, -1]
            b = z[mode][ix, -1]
            target = y[rows][ix, 15]
            scale = meta.scale.to_numpy()
            assert np.isfinite(a).all() and np.isfinite(b).all()
            old = pinball(a, target) / scale
            new = pinball(b, target) / scale
            d = (
                pd.DataFrame({"origin": meta.origin.to_numpy(), "a": old, "b": new})
                .groupby("origin", sort=True)
                .mean()
            )
            aa = d.a.to_numpy()
            bb = d.b.to_numpy()
            out[interface][ds][mode] = {
                "pinball_original": describe(old, meta, inds),
                "pinball_native": describe(new, meta, inds),
                "pinball_relative_change": {
                    "mean": float(bb.mean() / aa.mean() - 1),
                    "ci95": np.quantile(
                        bb[inds].mean(1) / aa[inds].mean(1) - 1, [0.025, 0.975]
                    ).tolist(),
                },
                "quantile_drift_context_scale": describe(
                    abs(b - a).mean(1) / scale, meta, inds
                ),
                "quantile_drift_width": describe(
                    abs(b - a).mean(1) / (a[:, 2] - a[:, 0]), meta, inds
                ),
                "outer_crossings_original": int((a[:, 2] <= a[:, 0]).sum()),
                "outer_crossings_native": int((b[:, 2] < b[:, 0]).sum()),
                "cases": len(meta),
            }
        s = out[interface][ds]["8"]
        print(
            interface,
            ds,
            "loss%",
            100 * s["pinball_relative_change"]["mean"],
            "CI",
            np.array(s["pinball_relative_change"]["ci95"]) * 100,
            "crossings",
            s["outer_crossings_original"],
            s["outer_crossings_native"],
            flush=True,
        )
(ROOT / "results/moirai2_analysis.json").write_text(json.dumps(out, indent=2) + "\n")
