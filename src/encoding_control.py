"""Measure the effect of zeroing missing coordinates after scaling."""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    windows = pd.read_csv(ROOT / "data/windows.csv")
    data = np.load(ROOT / "data/windows.npz")
    model = Predictor("moirai-1.1-R-base")
    rows = np.concatenate(
        [
            np.flatnonzero(windows.scope.eq("dev") & windows.dataset.eq(ds))[:4]
            for ds in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
    history = data["context"][rows]
    paused = np.pad(history, ((0, 0), (0, 8)), constant_values=np.nan)
    base = model.predict(history, 16)
    same = model.predict(history, 16, neutral_missing=True)
    original = model.predict(paused, 8)
    neutral = model.predict(paused, 8, neutral_missing=True)
    affine_native = (model.predict(2 * paused + 37, 8) - 37) / 2
    affine_neutral = (model.predict(2 * paused + 37, 8, neutral_missing=True) - 37) / 2
    report = {
        "development_rows": rows.tolist(),
        "fully_observed_max_change": float(abs(base - same).max()),
        "native_affine_error": float(abs(original - affine_native).max()),
        "neutral_affine_error": float(abs(neutral - affine_neutral).max()),
        "native_terminal_drift": float(abs(original[:, -1] - base[:, -1]).mean()),
        "neutral_terminal_drift": float(abs(neutral[:, -1] - base[:, -1]).mean()),
        "intervention": "unobserved normalized coordinates set to zero at in_proj, including automatic left padding",
        "chronology": "Mechanistic follow-up after held-out native forecasts and placeholder-control results. No fitting or threshold selection.",
    }
    assert report["fully_observed_max_change"] < 1e-4
    assert report["neutral_affine_error"] < 1e-3
    (ROOT / "results/encoding_development_check.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)
    rows = np.flatnonzero(windows.scope.eq("test"))
    history = data["context"][rows]
    paused = np.pad(history, ((0, 0), (0, 8)), constant_values=np.nan)
    start = time.perf_counter()
    q = model.predict(paused, 8, neutral_missing=True)
    np.savez_compressed(
        ROOT / "results/control_moirai-1.1-R-base_neutral_encoding.npz",
        rows=rows,
        taus=model.taus,
        quantiles=q,
    )
    print("neutral full evaluation", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
