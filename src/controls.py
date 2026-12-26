"""Locked g=8 comparators, with extra observations only in the fresh-data arm."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--refresh", action="store_true", help="Recompute existing forecasts")
    args = parser.parse_args()
    meta = pd.read_csv(ROOT / "data/windows.csv")
    data = np.load(ROOT / "data/windows.npz")
    rows = np.flatnonzero(meta.scope.eq("test"))
    history = data["context"][rows]
    targets = data["target"][rows]
    cache = np.load(ROOT / "results" / f"gap_{args.model}_test_full.npz")
    assert np.array_equal(rows, cache["rows"])
    pipe = Predictor(args.model)
    gap = 8
    modes = ["forward_fill", "median_fill", "fresh"]
    if args.model.startswith("moirai"):
        modes.extend(["masked_mean", "masked_forward_fill"])
    for mode in modes:
        dest = ROOT / "results" / f"control_{args.model}_{mode}.npz"
        if dest.exists() and not args.refresh:
            print("reusing", dest.name, flush=True)
            continue
        if mode in ["forward_fill", "masked_forward_fill"]:
            tail = np.repeat(history[:, -1:], gap, 1)
        elif mode == "median_fill":
            tail = cache["0"][:, :gap, 1].astype(np.float32)
        elif mode == "fresh":
            tail = targets[:, :gap]
        elif mode == "masked_mean":
            tail = np.repeat(history.mean(1, keepdims=True), gap, 1)
        inputs = np.concatenate([history, tail], axis=1)
        # The masked controls change the stored number but keep the slot unobserved.
        mask = np.ones(inputs.shape, bool)
        if mode.startswith("masked_"):
            mask[:, -gap:] = False
        start = time.perf_counter()
        quantiles = pipe.predict(inputs, 16 - gap, mask)
        np.savez_compressed(dest, rows=rows, taus=pipe.taus, quantiles=quantiles)
        info = {
            "mode": mode,
            "model": args.model,
            "gap": gap,
            "fixed_final_target": 16,
            "new_observations": gap if mode == "fresh" else 0,
            "runtime_seconds": time.perf_counter() - start,
            "forecast_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
        dest.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(args.model, mode, round(info["runtime_seconds"], 2), "s", flush=True)


if __name__ == "__main__":
    main()
