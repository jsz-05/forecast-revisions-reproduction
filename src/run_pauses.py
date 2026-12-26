"""Compare identical absolute targets during an externally scheduled data pause."""

from pathlib import Path
import os
import json
import argparse
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
from distribution_parameters import parameters

p = argparse.ArgumentParser()
p.add_argument("--model", default="chronos-2")
p.add_argument("--scope", default="dev")
p.add_argument("--full", action="store_true")
args = p.parse_args()
torch.set_num_threads(4)
torch.manual_seed(20261118)
meta = pd.read_csv(ROOT / "data/windows.csv")
rows = np.flatnonzero(meta.scope.eq(args.scope))
if not args.full:
    rows = np.concatenate(
        [
            np.flatnonzero(meta.scope.eq(args.scope) & meta.dataset.eq(ds))[::20][:32]
            for ds in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
ctx = np.load(ROOT / "data/windows.npz")["context"][rows]
models = Path(os.environ.get("FORECAST_MODEL_ROOT", ROOT / "models"))
taus = np.array([0.1, 0.5, 0.9])
out = {}
if args.model.startswith("moirai"):
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
    from moirai_adapter import compact_distribution
    from moirai_distribution import quantiles

    module = MoiraiModule.from_pretrained(str(models / args.model)).cpu().eval()
else:
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(
        str(models / args.model), device_map="cpu", torch_dtype=torch.float32
    )
    qt = np.array(pipe.model.config.chronos_config["quantiles"])
    idx = [np.argmin(abs(qt - t)) for t in taus]
for gap in [0, 1, 4, 8, 15]:
    start = time.perf_counter()
    xx = np.pad(ctx, ((0, 0), (0, gap)), constant_values=np.nan)
    h = 16 - gap
    arr = []
    if args.model.startswith("moirai"):
        model = (
            MoiraiForecast(
                prediction_length=h,
                context_length=xx.shape[-1],
                patch_size=16,
                num_samples=100,
                target_dim=1,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
                module=module,
            )
            .cpu()
            .eval()
        )
    for i in range(0, len(xx), 64):
        x = torch.from_numpy(xx[i : i + 64])
        with torch.inference_mode():
            if args.model.startswith("moirai"):
                dist = model._get_distr(
                    16,
                    past_target=torch.nan_to_num(x)[..., None],
                    past_observed_target=torch.isfinite(x)[..., None],
                    past_is_pad=torch.zeros(x.shape, dtype=torch.bool),
                )
                pp = parameters(compact_distribution(model, dist))
                q = quantiles(pp, taus)
            elif args.model == "chronos-2":
                q = (
                    torch.cat(
                        pipe.predict(
                            x[:, None, :],
                            prediction_length=h,
                            batch_size=64,
                            cross_learning=False,
                        ),
                        0,
                    )[:, idx, :]
                    .numpy()
                    .transpose(0, 2, 1)
                )
            else:
                q = pipe.predict(x, prediction_length=h)[:, idx, :].numpy().transpose(0, 2, 1)
        assert np.isfinite(q).all()
        arr.append(q)
    out[str(gap)] = np.concatenate(arr)
    print(args.model, "gap", gap, len(xx), round(time.perf_counter() - start, 2), flush=True)
name = f"gap_{args.model}_{args.scope}" + ("_full" if args.full else "_pilot")
np.savez_compressed(ROOT / "results" / f"{name}.npz", rows=rows, taus=taus, **out)
result = {}
for ds in ["ETF", "ETTh1", "ETTh2"]:
    ix = meta.iloc[rows].dataset.eq(ds).to_numpy()
    base = out["0"][ix]
    result[ds] = {}
    for g in [1, 4, 8, 15]:
        new = out[str(g)][ix]
        old = base[:, g:]
        w = (old[:, :, 2] - old[:, :, 0]).mean(1)
        result[ds][str(g)] = {
            "change_over_width": float((abs(new - old).mean((1, 2)) / w).mean()),
            "width_ratio": float(((new[:, :, 2] - new[:, :, 0]).mean(1) / w).mean()),
        }
(ROOT / "results" / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
