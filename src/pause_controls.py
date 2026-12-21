"""Vary the requested length and the location of eight missing entries.

Use the original evaluation rows and checkpoints. Save differences only, so
the offline analysis needs no financial observations or price forecasts.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("chronos-2", "chronos-bolt-small", "moirai-1.1-R-base", "moirai-2.0-R-small")
GAP = 8
HORIZON = 16


def load_model(name):
    if name == "moirai-2.0-R-small":
        from moirai2_predictor import Moirai2Predictor

        return Moirai2Predictor()
    from predictor import Predictor

    return Predictor(name)


def compare(model, context, original, paused, neutral=False):
    """The first eight outputs after the pause correspond to t+9 through t+16."""
    options = {"neutral_missing": True} if neutral else {}
    tail = np.pad(context, ((0, 0), (0, GAP)), constant_values=np.nan)
    head = np.pad(context, ((0, 0), (GAP, 0)), constant_values=np.nan)
    extended = model.predict(tail, HORIZON, **options)
    print("  extended request complete", flush=True)
    leading = model.predict(head, HORIZON, **options)

    # Padding at the left leaves the last observation at the forecast origin.
    # For the right-hand gap, t+16 is output 8 even in the longer request.
    width = original[:, -1, 2] - original[:, -1, 0]
    if not (width > 0).all():
        raise ValueError("Expected positive reference widths")

    def drift(endpoint):
        return np.abs(endpoint - original[:, -1]).mean(axis=1) / width

    shared = extended[:, : HORIZON - GAP]
    if shared.shape != paused.shape or shared.shape != (len(context), 8, 3):
        raise ValueError("Shared timestamps or quantile levels do not align")
    return {
        "request_abs_diff": np.abs(shared - paused),
        "leading": drift(leading[:, -1]),
        "trailing": drift(shared[:, -1]),
        "native": drift(paused[:, -1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--study", type=Path, default=ROOT, help="Directory with data/ and results/"
    )
    args = parser.parse_args()
    results = args.study / "results"
    meta = pd.read_csv(args.study / "data/windows.csv")
    rows = np.flatnonzero(meta.scope == "test")
    context = np.load(args.study / "data/windows.npz")["context"][rows]
    if context.shape != (len(rows), 256) or not np.isfinite(context).all():
        raise ValueError("Expected 256 available measurements per case")
    name = args.model
    filename = "replication_moirai2.npz" if name == MODELS[-1] else f"gap_{name}_test_full.npz"
    forecasts = np.load(results / filename)
    np.testing.assert_array_equal(forecasts["rows"], rows)
    model = load_model(name)
    np.testing.assert_array_equal(forecasts["taus"], model.taus)
    print(name, len(rows), "evaluation cases", flush=True)
    original = forecasts["0"]
    stats = compare(model, context, original, forecasts["8"])
    if name == "moirai-1.1-R-base":
        adjusted = np.load(results / f"control_{name}_neutral_encoding.npz")
        np.testing.assert_array_equal(adjusted["rows"], rows)
        extra = compare(model, context, original, adjusted["quantiles"], neutral=True)
        stats.update({f"neutral_{key}": value for key, value in extra.items()})
    for key, array in stats.items():
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite result in {key}")
        print(key, "median", np.median(array), "max", array.max(), flush=True)
    np.savez_compressed(results / f"pause_controls_{name}.npz", rows=rows, **stats)


if __name__ == "__main__":
    main()
