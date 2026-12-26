"""Post-hoc replication using the newer model's unmodified public predict API."""

from pathlib import Path
import os
import sys
import json
import time
import argparse

ROOT = Path(__file__).resolve().parents[1]
vendor = ROOT / "vendor/uni2ts2"
if vendor.exists():
    sys.path.insert(0, str(vendor))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from uni2ts.model.moirai2 import Moirai2Module, Moirai2Forecast

torch.set_num_threads(4)
torch.manual_seed(20261118)
module = (
    Moirai2Module.from_pretrained(
        str(Path(os.environ.get("MOIRAI2_MODEL_ROOT", ROOT / "models")) / "moirai-2.0-R-small")
    )
    .cpu()
    .eval()
)
p = argparse.ArgumentParser()
p.add_argument("--interface", choices=["array", "gluonts"], default="gluonts")
args = p.parse_args()
tag = "moirai2" if args.interface == "gluonts" else "moirai2_public_array"
taus = np.array([0.1, 0.5, 0.9])
idx = [module.quantile_levels.index(t) for t in taus]


def predict(x, h, batch=64):
    model = (
        Moirai2Forecast(
            prediction_length=h,
            context_length=x.shape[1],
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
            module=module,
        )
        .cpu()
        .eval()
    )
    arr = []
    for i in range(0, len(x), batch):
        # Copy each array because public preprocessing is allowed to mutate its input.
        with torch.inference_mode():
            if args.interface == "array":
                q = model.predict([v[:, None].copy() for v in x[i : i + batch]])
            else:
                transform = model.get_default_transform()
                entries = [
                    {"target": v.copy(), "start": pd.Period("2000-01-01", freq="D")}
                    for v in x[i : i + batch]
                ]
                transformed = list(transform.apply(entries, is_train=False))
                target = torch.tensor(
                    np.array([d["target"].T for d in transformed]), dtype=torch.float32
                )
                observed = torch.tensor(
                    np.array([d["observed_target"].T for d in transformed]), dtype=torch.bool
                )
                q = model(
                    past_target=target,
                    past_observed_target=observed,
                    past_is_pad=torch.zeros(target.shape[:2], dtype=torch.bool),
                ).numpy()
        if q.ndim == 4:
            q = q[..., 0]
        arr.append(q[:, idx].transpose(0, 2, 1))
    out = np.concatenate(arr)
    assert out.shape == (len(x), h, 3) and np.isfinite(out).all()
    return out


m = pd.read_csv(ROOT / "data/windows.csv")
z = np.load(ROOT / "data/windows.npz")
dev = np.concatenate(
    [
        np.flatnonzero(m.scope.eq("dev") & m.dataset.eq(ds))[:2]
        for ds in ["ETF", "ETTh1", "ETTh2"]
    ]
)
xx = np.pad(z["context"][dev], ((0, 0), (0, 8)), constant_values=np.nan)
q = predict(xx, 8)
repeat = predict(xx, 8)
single = predict(xx, 8, 1)
affine = (predict(xx * 2 + 37, 8) - 37) / 2
checks = {
    "repeat_error": float(abs(q - repeat).max()),
    "batch_error": float(abs(q - single).max()),
    "affine_error": float(abs(q - affine).max()),
    "interface": args.interface,
    "patch_size": module.patch_size,
}
assert checks["repeat_error"] == 0 and checks["batch_error"] < 1e-3
(ROOT / "results" / f"{tag}_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
print(checks, flush=True)
rows = np.flatnonzero(m.scope.eq("test"))
x = z["context"][rows]
y = z["target"][rows]
out = {}
start = time.perf_counter()
out["0"] = predict(x, 16)
for mode in ["8", "forward_fill", "median_fill", "fresh"]:
    if mode == "8":
        tail = np.full((len(x), 8), np.nan, dtype="float32")
    elif mode == "forward_fill":
        tail = np.repeat(x[:, -1:], 8, 1)
    elif mode == "median_fill":
        tail = out["0"][:, :8, 1]
    else:
        tail = y[:, :8]
    out[mode] = predict(np.concatenate([x, tail], axis=1), 8)
    print(mode, round(time.perf_counter() - start, 2), flush=True)
np.savez_compressed(ROOT / "results" / f"replication_{tag}.npz", rows=rows, taus=taus, **out)
rng = np.random.default_rng(2026111801)
x = np.cumsum(rng.normal(size=(512, 256)), axis=1)
x = (x - x[:, -1:] + 100).astype("float32")
a = predict(x, 16)[:, -1]
b = predict(np.pad(x, ((0, 0), (0, 8)), constant_values=np.nan), 8)[:, -1]


def expected(q):
    zz = (q - 100) / 4
    return (4 * norm.pdf(zz) + (q - 100) * (norm.cdf(zz) - taus)).mean(-1)


aa = expected(a)
bb = expected(b)
inds = rng.integers(0, len(x), size=(2000, len(x)))
res = {
    "contexts": 512,
    "oracle_expected_pinball": float(expected(100 + 4 * norm.ppf(taus))),
    "anchor_expected_pinball": float(aa.mean()),
    "native_expected_pinball": float(bb.mean()),
    "native_minus_anchor": float((bb - aa).mean()),
    "ci95": np.quantile((bb - aa)[inds].mean(1), [0.025, 0.975]).tolist(),
}
np.savez_compressed(ROOT / "results" / f"oracle_{tag}.npz", context=x, original=a, native=b)
(ROOT / "results" / f"oracle_{tag}.json").write_text(json.dumps(res, indent=2) + "\n")
print(res, flush=True)
