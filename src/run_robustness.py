"""Check shorter histories, longer forecasts and the air-quality data."""

from pathlib import Path
import argparse
import time
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--study", choices=["air", "config"], required=True)
a = p.parse_args()
if a.model == "moirai-2.0-R-small":
    from moirai2_predictor import Moirai2Predictor

    pipe = Moirai2Predictor()
else:
    from predictor import Predictor

    pipe = Predictor(a.model)
if a.study == "air":
    meta = pd.read_csv(ROOT / "data/air-quality/windows.csv")
    data = np.load(ROOT / "data/air-quality/windows.npz")
    rows = np.arange(len(meta))
    settings = [(256, 16, 8)]
else:
    meta = pd.read_csv(ROOT / "data/windows.csv")
    data = np.load(ROOT / "data/windows.npz")
    rows = np.flatnonzero(meta.scope.eq("test"))
    settings = [(128, 16, 8), (256, 32, 16)]
for length, horizon, gap in settings:
    # Keep the filenames used by the released score archive.
    path = ROOT / "results" / f"overnight_{a.study}_{a.model}_L{length}_H{horizon}_g{gap}.npz"
    if path.exists():
        print("Reusing", path.name, flush=True)
        continue
    x = data["context"][rows, -length:]
    y = data["target"][rows]
    start = time.perf_counter()
    result = {"rows": rows, "taus": np.array([0.1, 0.5, 0.9])}
    result["anchor"] = pipe.predict(x, horizon)
    missing = np.full((len(x), gap), np.nan, dtype=np.float32)
    result["native"] = pipe.predict(np.concatenate([x, missing], axis=1), horizon - gap)
    if a.study == "air":
        tails = {
            "forward_fill": np.repeat(x[:, -1:], gap, axis=1),
            "median_fill": result["anchor"][:, :gap, 1].astype(np.float32),
            "fresh": y[:, :gap],
        }
        for mode, tail in tails.items():
            result[mode] = pipe.predict(np.concatenate([x, tail], axis=1), horizon - gap)
        residual = x[:, 24:] - x[:, :-24]
        result["seasonal"] = np.stack(
            [
                x[:, -24 + (h - 1) % 24, None]
                + np.quantile(residual, [0.1, 0.5, 0.9], axis=1).T
                for h in range(1, horizon + 1)
            ],
            axis=1,
        )
    np.savez_compressed(path, **result)
    elapsed = time.perf_counter() - start
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "model": a.model,
                "study": a.study,
                "length": length,
                "horizon": horizon,
                "gap": gap,
                "cases": len(rows),
                "runtime_seconds": elapsed,
                "moirai2_interface": "gluonts" if a.model == "moirai-2.0-R-small" else None,
                "exploratory_followup": True,
            },
            indent=2,
        )
        + "\n"
    )
    print(path.name, len(rows), round(elapsed, 2), "seconds", flush=True)
