"""Compare the same targets after pauses of different lengths."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("ETF", "ETTh1", "ETTh2")
GAPS = (1, 4, 8, 15)
HORIZON = 16


def select_rows(windows, scope, full):
    eligible = windows.scope.eq(scope)
    if full:
        return np.flatnonzero(eligible)
    return np.concatenate(
        [
            np.flatnonzero(eligible & windows.dataset.eq(dataset))[::20][:32]
            for dataset in DATASETS
        ]
    )


def forecast_pauses(model, history):
    forecasts = {}
    for gap in (0, *GAPS):
        start = time.perf_counter()
        paused = np.pad(history, ((0, 0), (0, gap)), constant_values=np.nan)
        forecasts[str(gap)] = model.predict(paused, HORIZON - gap)
        elapsed = time.perf_counter() - start
        print(model.name, "gap", gap, len(history), round(elapsed, 2), flush=True)
    return forecasts


def summarize(windows, forecasts):
    results = {}
    for dataset in DATASETS:
        selected = windows.dataset.eq(dataset).to_numpy()
        original = forecasts["0"][selected]
        results[dataset] = {}
        for gap in GAPS:
            # The first forecast after the gap is step gap + 1 of the original request.
            reference = original[:, gap:]
            revised = forecasts[str(gap)][selected]
            width = (reference[:, :, 2] - reference[:, :, 0]).mean(1)
            new_width = (revised[:, :, 2] - revised[:, :, 0]).mean(1)
            movement = np.abs(revised - reference).mean((1, 2))
            results[dataset][str(gap)] = {
                "change_over_width": float((movement / width).mean()),
                "width_ratio": float((new_width / width).mean()),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="chronos-2")
    parser.add_argument("--scope", choices=("dev", "test"), default="dev")
    parser.add_argument("--full", action="store_true", help="Use every window in this split")
    args = parser.parse_args()

    windows = pd.read_csv(ROOT / "data/windows.csv")
    rows = select_rows(windows, args.scope, args.full)
    history = np.load(ROOT / "data/windows.npz")["context"][rows]
    model = Predictor(args.model)
    forecasts = forecast_pauses(model, history)
    summary = summarize(windows.iloc[rows], forecasts)

    size = "full" if args.full else "pilot"
    name = f"gap_{args.model}_{args.scope}_{size}"
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    np.savez_compressed(results / f"{name}.npz", rows=rows, taus=model.taus, **forecasts)
    (results / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
