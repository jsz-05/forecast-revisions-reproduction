"""Compare analytic quantiles/CDF with the vendor's own distribution sampler."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from uni2ts.model.moirai import MoiraiForecast

from distribution_parameters import parameters
from moirai_adapter import compact_distribution
from moirai_distribution import cdf, quantiles
from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    meta = pd.read_csv(ROOT / "data/windows.csv")
    z = np.load(ROOT / "data/windows.npz")
    rows = np.array(
        [
            np.flatnonzero(meta.scope.eq("dev") & meta.dataset.eq(ds))[0]
            for ds in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
    x = np.pad(z["context"][rows], ((0, 0), (0, 8)), constant_values=np.nan)
    pipe = Predictor("moirai-1.1-R-base")
    model = (
        MoiraiForecast(
            prediction_length=8,
            context_length=264,
            patch_size=16,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
            module=pipe.module,
        )
        .cpu()
        .eval()
    )
    t = torch.from_numpy(x)
    with torch.inference_mode():
        packed = model._get_distr(
            16,
            past_target=torch.nan_to_num(t)[..., None],
            past_observed_target=torch.isfinite(t)[..., None],
            past_is_pad=torch.zeros(t.shape, dtype=torch.bool),
        )
        compact = compact_distribution(model, packed)
        pp = parameters(compact)
        q = quantiles(pp, pipe.taus)
        torch.manual_seed(62718)
        sample = compact.sample((100000,)).numpy()
        empirical = np.mean(sample[..., None] <= q[None, ...], axis=0)
        theoretical = cdf(pp, q)
        tol = (
            6 * np.sqrt(np.maximum(theoretical * (1 - theoretical), 1e-6) / len(sample)) + 1e-4
        )
        error = abs(empirical - theoretical)
        assert np.all(error <= tol)
        # Quantiles may be at atoms. The bracketing definition, not F(q)==tau, applies.
        out = {
            "rows": rows.tolist(),
            "draws": len(sample),
            "maximum_cdf_error": float(error.max()),
            "max_error_over_six_se_tolerance": float(np.max(error / tol)),
            "passed": True,
            "sampler": "unmodified vendor AffineTransformed(Mixture) scalar law",
            "contexts": "development rows with 8 missing slots, official zero dummy and mask",
        }
    (ROOT / "results/moirai_sample_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
