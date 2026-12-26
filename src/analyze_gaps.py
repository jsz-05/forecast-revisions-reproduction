"""Paired, synchronized-date evaluation of the locked scheduled-pause protocol."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAUS = np.array([0.1, 0.5, 0.9])
MODELS = ["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base"]


def pinball(q, y):
    e = y[..., None] - q
    return np.maximum(TAUS * e, (TAUS - 1) * e).mean(-1)


def block_indices(n, block, seed=20261118, reps=2000):
    rng = np.random.default_rng(seed)
    start = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    return ((start[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def describe(values, meta, indices):
    v = (
        pd.DataFrame({"origin": meta.origin.to_numpy(), "value": values})
        .groupby("origin", sort=True)
        .value.mean()
        .to_numpy()
    )
    return {
        "mean": float(v.mean()),
        "ci95": np.quantile(v[indices].mean(1), [0.025, 0.975]).tolist(),
    }


def pair_summary(old, new, y, meta, block):
    # terminal target, or mean over common target timestamps
    if old.ndim == 2:
        old = old[:, None, :]
        new = new[:, None, :]
        y = y[:, None]
    scale = meta.scale.to_numpy()[:, None]
    oldloss = (pinball(old, y) / scale).mean(1)
    newloss = (pinball(new, y) / scale).mean(1)
    width = old[:, :, 2] - old[:, :, 0]
    newwidth = new[:, :, 2] - new[:, :, 0]
    if np.any(width <= 0) or np.any(newwidth < 0):
        raise ValueError("Nonpositive interval width")
    inds = block_indices(meta.origin.nunique(), block)
    result = {}
    result["quantile_drift_width"] = describe(
        abs(new - old).mean((1, 2)) / width.mean(1), meta, inds
    )
    result["median_drift_width"] = describe(
        abs(new[:, :, 1] - old[:, :, 1]).mean(1) / width.mean(1), meta, inds
    )
    result["width_ratio"] = describe(newwidth.mean(1) / width.mean(1), meta, inds)
    result["pinball_original"] = describe(oldloss, meta, inds)
    result["pinball_native"] = describe(newloss, meta, inds)
    result["pinball_difference"] = describe(newloss - oldloss, meta, inds)
    dat = (
        pd.DataFrame({"origin": meta.origin.to_numpy(), "old": oldloss, "new": newloss})
        .groupby("origin", sort=True)
        .mean()
    )
    a = dat.old.to_numpy()
    b = dat.new.to_numpy()
    result["pinball_relative_change"] = {
        "mean": float(b.mean() / a.mean() - 1),
        "ci95": np.quantile(b[inds].mean(1) / a[inds].mean(1) - 1, [0.025, 0.975]).tolist(),
    }
    for name, q in [("original", old), ("native", new)]:
        covered = ((y >= q[:, :, 0]) & (y <= q[:, :, 2])).mean(1)
        result["coverage_" + name] = describe(covered, meta, inds)
        mae = (abs(y - q[:, :, 1]) / scale).mean(1)
        result["mae_" + name] = describe(mae, meta, inds)
        ws = (
            (q[:, :, 2] - q[:, :, 0])
            + 10 * np.maximum(q[:, :, 0] - y, 0)
            + 10 * np.maximum(y - q[:, :, 2], 0)
        )
        result["interval_score_" + name] = describe((ws / scale).mean(1), meta, inds)
    threshold = meta.threshold.to_numpy()
    low = meta.direction.eq("lower").to_numpy()
    ao = np.where(low, old[:, -1, 0] <= threshold, old[:, -1, 2] >= threshold)
    an = np.where(low, new[:, -1, 0] <= threshold, new[:, -1, 2] >= threshold)
    result["alert_flip"] = describe((ao != an).astype(float), meta, inds)
    result["alert_original"] = float(ao.mean())
    result["alert_native"] = float(an.mean())
    result["cases"] = len(meta)
    result["origins"] = meta.origin.nunique()
    result["block_length"] = block
    return result


def main():
    meta = pd.read_csv(ROOT / "data/windows.csv")
    target = np.load(ROOT / "data/windows.npz")["target"]
    results = {}
    for model in MODELS:
        z = np.load(ROOT / "results" / f"gap_{model}_test_full.npz")
        rows = z["rows"]
        m = meta.iloc[rows]
        y = target[rows]
        results[model] = {}
        for ds in ["ETF", "ETTh1", "ETTh2"]:
            ix = m.dataset.eq(ds).to_numpy()
            mm = m[ix]
            block = 8 if ds == "ETF" else 7
            results[model][ds] = {}
            for g in [1, 4, 8, 15]:
                old = z["0"][ix]
                new = z[str(g)][ix]
                terminal = pair_summary(old[:, -1], new[:, -1], y[ix, 15], mm, block)
                suffix = pair_summary(old[:, g:], new, y[ix, g:16], mm, block)
                results[model][ds][str(g)] = {"terminal": terminal, "suffix": suffix}
            p = results[model][ds]["8"]["terminal"]
            print(
                model,
                ds,
                "drift",
                round(100 * p["quantile_drift_width"]["mean"], 2),
                "width ratio",
                round(p["width_ratio"]["mean"], 2),
                "loss%",
                round(100 * p["pinball_relative_change"]["mean"], 2),
                "CI",
                np.round(np.array(p["pinball_relative_change"]["ci95"]) * 100, 2),
                "flips%",
                round(100 * p["alert_flip"]["mean"], 2),
                "cov",
                round(p["coverage_original"]["mean"], 3),
                round(p["coverage_native"]["mean"], 3),
            )
    (ROOT / "results/gap_analysis.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
