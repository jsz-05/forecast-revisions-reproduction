"""Input-only pause-length sweep on fixed development histories."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
args = p.parse_args()
m = pd.read_csv(ROOT / "data/windows.csv")
z = np.load(ROOT / "data/windows.npz")
rows = np.concatenate(
    [
        np.flatnonzero(m.scope.eq("dev") & m.dataset.eq(ds))[::50][:8]
        for ds in ["ETF", "ETTh1", "ETTh2"]
    ]
)
x = z["context"][rows]
pipe = Predictor(args.model)
out = {}
for patch in [8, 16, 32] if args.model.startswith("moirai") else [16]:
    pipe.patch = patch
    q0 = pipe.predict(x, 32)[:, -1]
    for g in range(0, 25):
        xx = np.pad(x, ((0, 0), (0, g)), constant_values=np.nan)
        q = pipe.predict(xx, 32 - g)[:, -1]
        out[f"p{patch}_g{g}"] = q
np.savez_compressed(
    ROOT / "results" / f"phase_{args.model}.npz", rows=rows, taus=pipe.taus, **out
)
print(args.model, "phase sweep saved", flush=True)
