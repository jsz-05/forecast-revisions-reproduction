"""Recompute a held-out subset through the standalone adapter and compare caches."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
args = p.parse_args()
m = pd.read_csv(ROOT / "data/windows.csv")
z = np.load(ROOT / "data/windows.npz")
cache = np.load(ROOT / "results" / f"gap_{args.model}_test_full.npz")
mm = m.iloc[cache["rows"]]
idx = np.concatenate(
    [np.flatnonzero(mm.dataset.eq(ds))[::100][:4] for ds in ["ETF", "ETTh1", "ETTh2"]]
)
rows = cache["rows"][idx]
x = z["context"][rows]
pipe = Predictor(args.model)
errors = {}
for gap in [0, 8]:
    q = pipe.predict(np.pad(x, ((0, 0), (0, gap)), constant_values=np.nan), 16 - gap)
    expected = cache[str(gap)][idx]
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
