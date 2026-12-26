"""Check shorter histories, longer forecasts and the air-quality data."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--study", choices=["air", "config"], required=True)
    parser.add_argument("--refresh", action="store_true", help="Recompute existing forecasts")
    args = parser.parse_args()
    if args.model == "moirai-2.0-R-small":
        from moirai2_predictor import Moirai2Predictor

        pipe = Moirai2Predictor()
    else:
        from predictor import Predictor

        pipe = Predictor(args.model)
    if args.study == "air":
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
        path = (
            ROOT
            / "results"
            / f"overnight_{args.study}_{args.model}_L{length}_H{horizon}_g{gap}.npz"
        )
        if path.exists() and not args.refresh:
            print("Reusing", path.name, flush=True)
            continue
        history = data["context"][rows, -length:]
        targets = data["target"][rows]
        start = time.perf_counter()
        result = {"rows": rows, "taus": np.array([0.1, 0.5, 0.9])}
        result["anchor"] = pipe.predict(history, horizon)
        missing = np.full((len(history), gap), np.nan, dtype=np.float32)
        result["native"] = pipe.predict(
            np.concatenate([history, missing], axis=1), horizon - gap
        )
        if args.study == "air":
            tails = {
                "forward_fill": np.repeat(history[:, -1:], gap, axis=1),
                "median_fill": result["anchor"][:, :gap, 1].astype(np.float32),
                "fresh": targets[:, :gap],
            }
            for mode, tail in tails.items():
                result[mode] = pipe.predict(
                    np.concatenate([history, tail], axis=1), horizon - gap
                )
            residual = history[:, 24:] - history[:, :-24]
            result["seasonal"] = np.stack(
                [
                    history[:, -24 + (h - 1) % 24, None]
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
                    "model": args.model,
                    "study": args.study,
                    "length": length,
                    "horizon": horizon,
                    "gap": gap,
                    "cases": len(rows),
                    "runtime_seconds": elapsed,
                    "moirai2_interface": "gluonts"
                    if args.model == "moirai-2.0-R-small"
                    else None,
                    "exploratory_followup": True,
                },
                indent=2,
            )
            + "\n"
        )
        print(path.name, len(rows), round(elapsed, 2), "seconds", flush=True)


if __name__ == "__main__":
    main()
