"""Horizon-independent empirical increment and seasonal-residual forecasts."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
m = pd.read_csv(ROOT / "data/windows.csv")
rows = np.flatnonzero(m.scope.eq("test"))
x = np.load(ROOT / "data/windows.npz")["context"][rows]
out = []
taus = [0.1, 0.5, 0.9]
for i, row in zip(x, m.iloc[rows].itertuples()):
    q = []
    for h in range(1, 17):
        if row.dataset == "ETF":
            # Ratios preserve positive adjusted wealth. No future value enters the fit.
            inc = np.log(i[h:] / i[:-h])
            v = i[-1] * np.exp(np.quantile(inc, taus))
        else:
            lag = 24 * int(np.ceil(h / 24))
            res = i[lag:] - i[:-lag]
            v = i[-24 + (h - 1) % 24] + np.quantile(res, taus)
        q.append(v)
    out.append(q)
np.savez_compressed(
    ROOT / "results/conventional_test.npz", rows=rows, taus=taus, quantiles=np.array(out)
)
print("Saved conventional forecasts", len(rows))
