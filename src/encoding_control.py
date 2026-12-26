from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "data/windows.csv")
z = np.load(ROOT / "data/windows.npz")
pipe = Predictor("moirai-1.1-R-base")
rows = np.concatenate(
    [
        np.flatnonzero(m.scope.eq("dev") & m.dataset.eq(ds))[:4]
        for ds in ["ETF", "ETTh1", "ETTh2"]
    ]
)
x = z["context"][rows]
xx = np.pad(x, ((0, 0), (0, 8)), constant_values=np.nan)
base = pipe.predict(x, 16)
same = pipe.predict(x, 16, neutral_missing=True)
original = pipe.predict(xx, 8)
neutral = pipe.predict(xx, 8, neutral_missing=True)
affine_native = (pipe.predict(2 * xx + 37, 8) - 37) / 2
affine_neutral = (pipe.predict(2 * xx + 37, 8, neutral_missing=True) - 37) / 2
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
rows = np.flatnonzero(m.scope.eq("test"))
x = z["context"][rows]
xx = np.pad(x, ((0, 0), (0, 8)), constant_values=np.nan)
start = time.perf_counter()
q = pipe.predict(xx, 8, neutral_missing=True)
np.savez_compressed(
    ROOT / "results/control_moirai-1.1-R-base_neutral_encoding.npz",
    rows=rows,
    taus=pipe.taus,
    quantiles=q,
)
print("neutral full evaluation", time.perf_counter() - start, flush=True)
