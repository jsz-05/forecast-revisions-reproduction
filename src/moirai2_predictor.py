"""Pinned Moirai-2 prediction routes and a minimal array-shape repair."""

from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
vendor = ROOT / "vendor/uni2ts2"
if vendor.exists():
    sys.path.insert(0, str(vendor))
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from uni2ts.model.moirai2 import Moirai2Module, Moirai2Forecast
from uni2ts.transform.imputation import CausalMeanImputation


class TimeFirstCausalMean:
    """Adapt the public time-by-feature array to the imputer's feature-by-time axis."""

    def __call__(self, values):
        values = np.asarray(values)
        if values.ndim == 1:
            return CausalMeanImputation()(values.copy())
        if values.ndim != 2:
            raise ValueError("Expected time or time-by-feature array")
        return CausalMeanImputation()(values.T.copy()).T


class Moirai2Predictor:
    def __init__(self, model_root=None):
        torch.set_num_threads(4)
        torch.manual_seed(20261118)
        root = Path(model_root or os.environ.get("MOIRAI2_MODEL_ROOT", ROOT / "models"))
        self.module = (
            Moirai2Module.from_pretrained(str(root / "moirai-2.0-R-small")).cpu().eval()
        )
        self.taus = np.array([0.1, 0.5, 0.9])
        self.indices = [self.module.quantile_levels.index(q) for q in self.taus]

    def predict(self, x, h, batch=64, interface="gluonts"):
        x = np.asarray(x, dtype=np.float32)
        model = (
            Moirai2Forecast(
                prediction_length=h,
                context_length=x.shape[1],
                target_dim=1,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
                module=self.module,
            )
            .cpu()
            .eval()
        )
        outputs = []
        transform = model.get_default_transform()
        for i in range(0, len(x), batch):
            values = x[i : i + batch]
            with torch.inference_mode():
                if interface == "gluonts":
                    entries = [
                        {"target": v.copy(), "start": pd.Period("2000-01-01", freq="D")}
                        for v in values
                    ]
                    transformed = list(transform.apply(entries, is_train=False))
                    target = torch.tensor(
                        np.array([d["target"].T for d in transformed]), dtype=torch.float32
                    )
                    observed = torch.tensor(
                        np.array([d["observed_target"].T for d in transformed]),
                        dtype=torch.bool,
                    )
                    q = model(
                        past_target=target,
                        past_observed_target=observed,
                        past_is_pad=torch.zeros(target.shape[:2], dtype=torch.bool),
                    ).numpy()
                elif interface in ("array", "corrected_array"):
                    cm = (
                        patch(
                            "uni2ts.model.moirai2.forecast.CausalMeanImputation",
                            TimeFirstCausalMean,
                        )
                        if interface == "corrected_array"
                        else nullcontext()
                    )
                    with cm:
                        q = model.predict([v[:, None].copy() for v in values])
                else:
                    raise ValueError(interface)
            if q.ndim == 4:
                q = q[..., 0]
            outputs.append(q[:, self.indices].transpose(0, 2, 1))
        result = np.concatenate(outputs)
        assert result.shape == (len(x), h, 3) and np.isfinite(result).all()
        return result
