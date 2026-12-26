"""Compare price levels with changes from the last price at a fixed target."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def predict(study):
    """Rerun Moirai-1.1 on the same weekly ETF histories in both coordinates."""
    import pandas as pd

    from predictor import Predictor

    rows = pd.read_csv(study / "data/windows.csv")
    use = (rows.scope == "test") & (rows.dataset == "ETF")
    with np.load(study / "data/windows.npz") as data:
        history = data["context"][use.to_numpy()]
    assert history.shape[1] == 256 and np.all(history[:, -1] == 100)

    model = Predictor("moirai-1.1-R-base")
    forecasts = {}
    for request, gap in [("original", 0), ("paused", 8)]:
        for units, offset in [("level", 0), ("change", 100)]:
            # Subtract before the model fills missing entries. Restore dollars
            # before applying either cutoff. The target is always step 16.
            x = np.pad(history - offset, ((0, 0), (0, gap)), constant_values=np.nan)
            q = model.predict(x, 16 - gap)
            forecasts[f"{request}_{units}"] = q[:, -1, :] + offset
    return forecasts


def compare(a, b):
    """Each row contains the 10th, 50th and 90th percentiles in dollars."""
    assert a.shape == b.shape and a.ndim == 2 and a.shape[1] == 3
    assert np.isfinite(a).all() and np.isfinite(b).all()
    movement = np.abs(a - b).mean(axis=1)
    result = {"cases": len(a), "median_movement": float(np.median(movement))}
    for cutoff in (95, 99):
        flip = (a[:, 0] <= cutoff) != (b[:, 0] <= cutoff)
        result[f"flips_at_{cutoff}"] = int(flip.sum())
    return result


def summarize(q):
    return {
        "original_level_vs_change": compare(q["original_level"], q["original_change"]),
        "paused_level_vs_change": compare(q["paused_level"], q["paused_change"]),
        "original_vs_paused_level": compare(q["original_level"], q["paused_level"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--infer", action="store_true", help="Run the pinned model on prepared data"
    )
    parser.add_argument("--study", type=Path, default=ROOT, help="Root of the prepared study")
    args = parser.parse_args()
    out = args.study / "results"
    out.mkdir(exist_ok=True)
    if args.infer:
        forecasts = predict(args.study)
        np.savez_compressed(out / "etf_reference.npz", **forecasts)
        result = summarize(forecasts)
    else:
        with np.load(ROOT / "cached/etf_reference.npz") as forecasts:
            result = summarize(forecasts)
    report = json.dumps(result, indent=2)
    (out / "etf_reference.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
