"""Input-only pause-length sweep on fixed development histories."""

from pathlib import Path
import argparse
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
    rows = np.concatenate(
        [
            np.flatnonzero(windows.scope.eq("dev") & windows.dataset.eq(ds))[::50][:8]
            for ds in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
    history = data["context"][rows]
    model = Predictor(args.model)
    out = {}
    for patch in [8, 16, 32] if args.model.startswith("moirai") else [16]:
        model.patch = patch
        for g in range(0, 25):
            paused = np.pad(history, ((0, 0), (0, g)), constant_values=np.nan)
            q = model.predict(paused, 32 - g)[:, -1]
            out[f"p{patch}_g{g}"] = q
    np.savez_compressed(
        ROOT / "results" / f"phase_{args.model}.npz", rows=rows, taus=model.taus, **out
    )
    print(args.model, "phase sweep saved", flush=True)


if __name__ == "__main__":
    main()
