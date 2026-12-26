"""Build the ETF and transformer windows in the order used by the saved forecasts."""

import hashlib
import json
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
HISTORY = 256
FUTURE = 64


def etf_windows(panel):
    for symbol, group in panel.groupby("symbol", sort=True):
        group = group.sort_values("date").reset_index(drop=True)
        prices = group.adj_close.to_numpy()
        dates = group.date
        week_ends = group.groupby(dates.dt.to_period("W-FRI")).tail(1).index
        for i in week_ends:
            if i < HISTORY - 1 or i + FUTURE >= len(prices):
                continue
            start, end = dates.iloc[i], dates.iloc[i + FUTURE]
            if 2014 <= start.year <= 2016 and symbol in ("SPY", "IWM") and end.year <= 2016:
                scope = "dev"
            elif 2017 <= start.year <= 2025 and end.year <= 2025:
                scope = "test"
            else:
                continue

            # A $100 holding at the last close makes $95 the same alert for each fund.
            history = 100 * prices[i - HISTORY + 1 : i + 1] / prices[i]
            target = 100 * prices[i + 1 : i + FUTURE + 1] / prices[i]
            yield ("ETF", symbol, str(start.date()), scope, 95.0, "lower", history, target)


def electricity_windows():
    for dataset in ("ETTh1", "ETTh2"):
        table = pd.read_csv(DATA / f"{dataset}.csv")
        for series in table.columns[1:]:
            readings = table[series].to_numpy()
            threshold = np.quantile(readings[:8640], 0.95)
            # In the hourly files, the origin labels the first forecast hour.
            for scope, first, end in [("dev", 8640, 11520), ("test", 11520, 14400)]:
                for i in range(first, end - FUTURE, 24):
                    history = readings[i - HISTORY : i]
                    target = readings[i : i + FUTURE]
                    yield (
                        dataset,
                        series,
                        table.date.iloc[i],
                        scope,
                        threshold,
                        "upper",
                        history,
                        target,
                    )


def main():
    panel = pd.read_csv(DATA / "etf_panel.csv", parse_dates=["date"])
    records, histories, targets = [], [], []
    windows = chain(etf_windows(panel), electricity_windows())
    for dataset, series, origin, scope, threshold, direction, history, target in windows:
        scale = max(np.abs(np.diff(history)).mean(), 1e-8)
        records.append((dataset, series, origin, scope, threshold, direction, scale))
        histories.append(history)
        targets.append(target)
    columns = ["dataset", "series", "origin", "scope", "threshold", "direction", "scale"]
    meta = pd.DataFrame(records, columns=columns)
    meta.to_csv(DATA / "windows.csv", index=False)
    np.savez_compressed(
        DATA / "windows.npz",
        context=np.array(histories, dtype=np.float32),
        target=np.array(targets, dtype=np.float32),
    )
    groups = meta.groupby(["dataset", "scope"])
    summary = {
        "context": HISTORY,
        "scored_max": FUTURE,
        "rows": len(meta),
        "counts": str(groups.size().to_dict()),
        "source_etf_sha256": hashlib.sha256((DATA / "etf_panel.csv").read_bytes()).hexdigest(),
    }
    (DATA / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        groups.agg(
            cases=("origin", "size"),
            origins=("origin", "nunique"),
            start=("origin", "min"),
            end=("origin", "max"),
        ).to_string()
    )


if __name__ == "__main__":
    main()
