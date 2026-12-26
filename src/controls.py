"""Locked g=8 comparators, with extra observations only in the fresh-data arm."""

from pathlib import Path
import argparse
import time
import json
import hashlib
import numpy as np
import pandas as pd
from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
args = p.parse_args()
meta = pd.read_csv(ROOT / "data/windows.csv")
z = np.load(ROOT / "data/windows.npz")
rows = np.flatnonzero(meta.scope.eq("test"))
x = z["context"][rows]
y = z["target"][rows]
cache = np.load(ROOT / "results" / f"gap_{args.model}_test_full.npz")
assert np.array_equal(rows, cache["rows"])
pipe = Predictor(args.model)
out = {}
timings = {}
g = 8
for mode in ["forward_fill", "median_fill", "fresh"] + (
    ["masked_mean", "masked_forward_fill"] if args.model.startswith("moirai") else []
):
    dest = ROOT / "results" / f"control_{args.model}_{mode}.npz"
    if dest.exists():
        print("reusing", dest.name, flush=True)
        continue
    if mode in ["forward_fill", "masked_forward_fill"]:
        tail = np.repeat(x[:, -1:], g, 1)
    elif mode == "median_fill":
        tail = cache["0"][:, :g, 1].astype(np.float32)
    elif mode == "fresh":
        tail = y[:, :g]
    elif mode == "masked_mean":
        tail = np.repeat(x.mean(1, keepdims=True), g, 1)
    xx = np.concatenate([x, tail], axis=1)
    mask = np.ones(xx.shape, bool)
    if mode.startswith("masked_"):
        mask[:, -g:] = False
    start = time.perf_counter()
    pred = pipe.predict(xx, 16 - g, mask)
    np.savez_compressed(dest, rows=rows, taus=pipe.taus, quantiles=pred)
    info = {
        "mode": mode,
        "model": args.model,
        "gap": g,
        "fixed_final_target": 16,
        "new_observations": g if mode == "fresh" else 0,
        "runtime_seconds": time.perf_counter() - start,
        "forecast_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }
    dest.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(args.model, mode, round(info["runtime_seconds"], 2), "s", flush=True)
