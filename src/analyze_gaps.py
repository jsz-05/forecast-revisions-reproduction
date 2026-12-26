"""Compare original and revised forecasts at matching target times."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAUS = np.array([0.1, 0.5, 0.9])
MODELS = ["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base"]


def pinball(q, y):
    """Average the 10th, 50th and 90th percentile losses at each target."""
    e = y[..., None] - q
    return np.maximum(TAUS * e, (TAUS - 1) * e).mean(-1)


def block_indices(n, block, seed=20261118, reps=2000):
    """Sample blocks of consecutive dates, wrapping from the last date to the first."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, n, size=(reps, int(np.ceil(n / block))))
    return ((start[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def describe(values, meta, indices):
    """Average within each date first so a date with more series gets the same weight."""
    daily = (
        pd.DataFrame({"origin": meta.origin.to_numpy(), "value": values})
        .groupby("origin", sort=True)
        .value.mean()
        .to_numpy()
    )
    return {
        "mean": float(daily.mean()),
        "ci95": np.quantile(daily[indices].mean(1), [0.025, 0.975]).tolist(),
    }


def pair_summary(old, new, y, meta, block):
    """Score one terminal target or a sequence shared by both forecasts."""
    if old.ndim == 2:
        old = old[:, None, :]
        new = new[:, None, :]
        y = y[:, None]
    scale = meta.scale.to_numpy()[:, None]
    original_loss = (pinball(old, y) / scale).mean(1)
    revised_loss = (pinball(new, y) / scale).mean(1)
    width = old[:, :, 2] - old[:, :, 0]
    revised_width = new[:, :, 2] - new[:, :, 0]
    if np.any(width <= 0) or np.any(revised_width < 0):
        raise ValueError("Nonpositive interval width")
    draws = block_indices(meta.origin.nunique(), block)
    result = {}
    result["quantile_drift_width"] = describe(
        abs(new - old).mean((1, 2)) / width.mean(1), meta, draws
    )
    result["median_drift_width"] = describe(
        abs(new[:, :, 1] - old[:, :, 1]).mean(1) / width.mean(1), meta, draws
    )
    result["width_ratio"] = describe(revised_width.mean(1) / width.mean(1), meta, draws)
    result["pinball_original"] = describe(original_loss, meta, draws)
    result["pinball_native"] = describe(revised_loss, meta, draws)
    result["pinball_difference"] = describe(revised_loss - original_loss, meta, draws)
    by_date = (
        pd.DataFrame(
            {"origin": meta.origin.to_numpy(), "old": original_loss, "new": revised_loss}
        )
        .groupby("origin", sort=True)
        .mean()
    )
    before = by_date.old.to_numpy()
    after = by_date.new.to_numpy()
    result["pinball_relative_change"] = {
        "mean": float(after.mean() / before.mean() - 1),
        "ci95": np.quantile(
            after[draws].mean(1) / before[draws].mean(1) - 1, [0.025, 0.975]
        ).tolist(),
    }
    for name, q in [("original", old), ("native", new)]:
        covered = ((y >= q[:, :, 0]) & (y <= q[:, :, 2])).mean(1)
        result["coverage_" + name] = describe(covered, meta, draws)
        mae = (abs(y - q[:, :, 1]) / scale).mean(1)
        result["mae_" + name] = describe(mae, meta, draws)
        interval_score = (
            (q[:, :, 2] - q[:, :, 0])
            + 10 * np.maximum(q[:, :, 0] - y, 0)
            + 10 * np.maximum(y - q[:, :, 2], 0)
        )
        result["interval_score_" + name] = describe(
            (interval_score / scale).mean(1), meta, draws
        )
    threshold = meta.threshold.to_numpy()
    low = meta.direction.eq("lower").to_numpy()
    original_alert = np.where(low, old[:, -1, 0] <= threshold, old[:, -1, 2] >= threshold)
    revised_alert = np.where(low, new[:, -1, 0] <= threshold, new[:, -1, 2] >= threshold)
    result["alert_flip"] = describe(
        (original_alert != revised_alert).astype(float), meta, draws
    )
    result["alert_original"] = float(original_alert.mean())
    result["alert_native"] = float(revised_alert.mean())
    result["cases"] = len(meta)
    result["origins"] = meta.origin.nunique()
    result["block_length"] = block
    return result


def compare_gaps(forecasts, targets, windows, dataset):
    selected = windows.dataset.eq(dataset).to_numpy()
    meta = windows[selected]
    block = 8 if dataset == "ETF" else 7
    original = forecasts["0"][selected]
    actual = targets[selected, :16]
    comparisons = {}
    for gap in (1, 4, 8, 15):
        revised = forecasts[str(gap)][selected]
        # Both end at step 16. For the full overlap, skip the missing hours on the left.
        comparisons[str(gap)] = {
            "terminal": pair_summary(
                original[:, -1], revised[:, -1], actual[:, -1], meta, block
            ),
            "suffix": pair_summary(original[:, gap:], revised, actual[:, gap:], meta, block),
        }
    return comparisons


def main():
    windows = pd.read_csv(ROOT / "data/windows.csv")
    targets = np.load(ROOT / "data/windows.npz")["target"]
    results = {}
    for model in MODELS:
        results[model] = {}
        with np.load(ROOT / "results" / f"gap_{model}_test_full.npz") as forecasts:
            rows = forecasts["rows"]
            test_windows = windows.iloc[rows]
            for dataset in ["ETF", "ETTh1", "ETTh2"]:
                comparisons = compare_gaps(forecasts, targets[rows], test_windows, dataset)
                results[model][dataset] = comparisons
                primary = comparisons["8"]["terminal"]
                drift = primary["quantile_drift_width"]["mean"]
                loss = primary["pinball_relative_change"]["mean"]
                flips = primary["alert_flip"]["mean"]
                print(
                    f"{model} {dataset}: drift {drift:.2%}, loss change {loss:+.2%}, alerts changed {flips:.2%}"
                )
    (ROOT / "results/gap_analysis.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
