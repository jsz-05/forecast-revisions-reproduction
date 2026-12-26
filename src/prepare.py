from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
L = 256
H = 64
records = []
xx = []
yy = []
panel = pd.read_csv(ROOT / "data/etf_panel.csv", parse_dates=["date"])
for symbol, g in panel.groupby("symbol", sort=True):
    g = g.sort_values("date").reset_index(drop=True)
    values = g.adj_close.to_numpy()
    dates = g.date
    indices = g.groupby(dates.dt.to_period("W-FRI")).tail(1).index
    for i in indices:
        if i < L - 1 or i + H >= len(g):
            continue
        start, end = dates.iloc[i], dates.iloc[i + H]
        scope = (
            "dev"
            if start.year in [2014, 2015, 2016]
            and symbol in ["SPY", "IWM"]
            and end.year <= 2016
            else "test"
            if 2017 <= start.year <= 2025 and end.year <= 2025
            else None
        )
        if scope is None:
            continue
        x = 100 * values[i - L + 1 : i + 1] / values[i]
        y = 100 * values[i + 1 : i + H + 1] / values[i]
        records.append(
            dict(
                dataset="ETF",
                series=symbol,
                origin=str(start.date()),
                scope=scope,
                threshold=95.0,
                direction="lower",
                scale=max(np.abs(np.diff(x)).mean(), 1e-8),
            )
        )
        xx.append(x)
        yy.append(y)
for ds in ["ETTh1", "ETTh2"]:
    df = pd.read_csv(ROOT / "data" / f"{ds}.csv")
    for col in df.columns[1:]:
        v = df[col].to_numpy()
        threshold = np.quantile(v[:8640], 0.95)
        for scope, first, end in [("dev", 8640, 11520), ("test", 11520, 14400)]:
            for origin in range(first, end - H, 24):
                x = v[origin - L : origin]
                y = v[origin : origin + H]
                records.append(
                    dict(
                        dataset=ds,
                        series=col,
                        origin=df.date.iloc[origin],
                        scope=scope,
                        threshold=threshold,
                        direction="upper",
                        scale=max(np.abs(np.diff(x)).mean(), 1e-8),
                    )
                )
                xx.append(x)
                yy.append(y)
meta = pd.DataFrame(records)
meta.to_csv(ROOT / "data/windows.csv", index=False)
np.savez_compressed(
    ROOT / "data/windows.npz",
    context=np.array(xx, dtype=np.float32),
    target=np.array(yy, dtype=np.float32),
)
out = {
    "context": L,
    "scored_max": H,
    "rows": len(meta),
    "counts": meta.groupby(["dataset", "scope"]).size().to_dict().__str__(),
    "source_etf_sha256": hashlib.sha256((ROOT / "data/etf_panel.csv").read_bytes()).hexdigest(),
}
(ROOT / "data/preparation.json").write_text(json.dumps(out, indent=2) + "\n")
print(
    meta.groupby(["dataset", "scope"])
    .agg(
        cases=("origin", "size"),
        origins=("origin", "nunique"),
        start=("origin", "min"),
        end=("origin", "max"),
    )
    .to_string()
)
