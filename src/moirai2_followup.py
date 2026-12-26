"""Run the Moirai-2 comparison through either of its two public interfaces."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from moirai2_predictor import Moirai2Predictor
from oracle import run_gaussian_check

ROOT = Path(__file__).resolve().parents[1]


def check_predictions(predict, history):
    paused = np.pad(history, ((0, 0), (0, 8)), constant_values=np.nan)
    reference = predict(paused, 8)
    repeated = predict(paused, 8)
    single = predict(paused, 8, batch=1)
    rescaled = (predict(paused * 2 + 37, 8) - 37) / 2
    checks = {
        "repeat_error": float(abs(reference - repeated).max()),
        "batch_error": float(abs(reference - single).max()),
        "affine_error": float(abs(reference - rescaled).max()),
    }
    assert checks["repeat_error"] == 0 and checks["batch_error"] < 1e-3
    return checks


def forecast_controls(predict, history, targets):
    original = predict(history, 16)
    tails = {
        "8": np.full((len(history), 8), np.nan, dtype=np.float32),
        "forward_fill": np.repeat(history[:, -1:], 8, axis=1),
        "median_fill": original[:, :8, 1],
        "fresh": targets[:, :8],
    }
    forecasts = {"0": original}
    for name, tail in tails.items():
        forecasts[name] = predict(np.concatenate([history, tail], axis=1), 8)
    return forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", choices=["array", "gluonts"], default="gluonts")
    args = parser.parse_args()
    tag = "moirai2" if args.interface == "gluonts" else "moirai2_public_array"
    model = Moirai2Predictor()
    predict = partial(model.predict, interface=args.interface)
    windows = pd.read_csv(ROOT / "data/windows.csv")
    with np.load(ROOT / "data/windows.npz") as data:
        history, targets = data["context"], data["target"]

    dev = np.concatenate(
        [
            np.flatnonzero(windows.scope.eq("dev") & windows.dataset.eq(dataset))[:2]
            for dataset in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
    checks = check_predictions(predict, history[dev])
    checks.update(interface=args.interface, patch_size=model.module.patch_size)
    results = ROOT / "results"
    (results / f"{tag}_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks, flush=True)

    rows = np.flatnonzero(windows.scope.eq("test"))
    forecasts = forecast_controls(predict, history[rows], targets[rows])
    np.savez_compressed(
        results / f"replication_{tag}.npz", rows=rows, taus=model.taus, **forecasts
    )
    run_gaussian_check(predict, model.taus, tag, include_regret=False)


if __name__ == "__main__":
    main()
