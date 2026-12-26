"""Recompute a held-out subset through the standalone adapter and compare caches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    windows = pd.read_csv(ROOT / "data/windows.csv")
    data = np.load(ROOT / "data/windows.npz")
    cache = np.load(ROOT / "results" / f"gap_{args.model}_test_full.npz")
    test_windows = windows.iloc[cache["rows"]]
    subset = np.concatenate(
        [
            np.flatnonzero(test_windows.dataset.eq(ds))[::100][:4]
            for ds in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
    rows = cache["rows"][subset]
    history = data["context"][rows]
    model = Predictor(args.model)
    errors = {}
    for gap in [0, 8]:
        q = model.predict(np.pad(history, ((0, 0), (0, gap)), constant_values=np.nan), 16 - gap)
        expected = cache[str(gap)][subset]
        err = float(abs(q - expected).max())
        errors[str(gap)] = err
        np.testing.assert_allclose(q, expected, rtol=1e-5, atol=1e-4)
    out = {
        "model": args.model,
        "passed": True,
        "rows": rows.tolist(),
        "maximum_absolute_errors": errors,
    }
    (ROOT / "results" / f"adapter_cache_{args.model}.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
