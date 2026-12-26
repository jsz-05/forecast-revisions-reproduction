"""Horizon-independent empirical increment and seasonal-residual forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    windows = pd.read_csv(ROOT / "data/windows.csv")
    rows = np.flatnonzero(windows.scope.eq("test"))
    histories = np.load(ROOT / "data/windows.npz")["context"][rows]
    predictions = []
    taus = [0.1, 0.5, 0.9]
    for history, row in zip(histories, windows.iloc[rows].itertuples()):
        forecast = []
        for horizon in range(1, 17):
            if row.dataset == "ETF":
                # Ratios preserve positive adjusted wealth. No future value enters the fit.
                returns = np.log(history[horizon:] / history[:-horizon])
                quantiles = history[-1] * np.exp(np.quantile(returns, taus))
            else:
                lag = 24 * int(np.ceil(horizon / 24))
                residuals = history[lag:] - history[:-lag]
                quantiles = history[-24 + (horizon - 1) % 24] + np.quantile(residuals, taus)
            forecast.append(quantiles)
        predictions.append(forecast)
    np.savez_compressed(
        ROOT / "results/conventional_test.npz",
        rows=rows,
        taus=taus,
        quantiles=np.array(predictions),
    )
    print("Saved conventional forecasts", len(rows))


if __name__ == "__main__":
    main()
