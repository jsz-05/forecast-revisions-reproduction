"""Common deterministic, univariate prediction adapter for three pinned models."""

import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import torch

from distribution_parameters import parameters


class Predictor:
    def __init__(self, name, model_root=None, patch=16):
        self.name = name
        self.patch = patch
        if model_root is None:
            model_root = Path(
                os.environ.get(
                    "FORECAST_MODEL_ROOT", Path(__file__).resolve().parents[1] / "models"
                )
            )
        self.taus = np.array([0.1, 0.5, 0.9])
        torch.set_num_threads(4)
        torch.manual_seed(20261118)
        if name.startswith("moirai"):
            from uni2ts.model.moirai import MoiraiModule

            self.module = MoiraiModule.from_pretrained(str(model_root / name)).cpu().eval()
        else:
            from chronos import BaseChronosPipeline

            self.pipe = BaseChronosPipeline.from_pretrained(
                str(model_root / name), device_map="cpu", torch_dtype=torch.float32
            )
            qt = np.array(self.pipe.model.config.chronos_config["quantiles"])
            self.qidx = [np.argmin(abs(qt - t)) for t in self.taus]

    def predict(self, x, h, observed=None, batch=64, neutral_missing=False):
        x = np.asarray(x, dtype=np.float32)
        if observed is None:
            observed = np.isfinite(x)
        observed = np.asarray(observed, dtype=bool)
        assert x.ndim == 2 and x.shape == observed.shape and np.isfinite(x[observed]).all()
        if self.name.startswith("moirai"):
            from uni2ts.model.moirai import MoiraiForecast

            from moirai_adapter import compact_distribution
            from moirai_distribution import quantiles

            model = (
                MoiraiForecast(
                    prediction_length=h,
                    context_length=x.shape[-1],
                    patch_size=self.patch,
                    num_samples=100,
                    target_dim=1,
                    feat_dynamic_real_dim=0,
                    past_feat_dynamic_real_dim=0,
                    module=self.module,
                )
                .cpu()
                .eval()
            )
        else:
            # Native Chronos's public API represents unobserved entries as NaN.
            x = np.where(observed, x, np.nan)
        outputs = []
        for i in range(0, len(x), batch):
            t = torch.from_numpy(x[i : i + batch])
            mask = torch.from_numpy(observed[i : i + batch])
            with torch.inference_mode():
                if self.name.startswith("moirai"):
                    from contextlib import nullcontext

                    from missing_encoding import neutral_missing_coordinates

                    cm = (
                        neutral_missing_coordinates(self.module)
                        if neutral_missing
                        else nullcontext()
                    )
                    with cm:
                        dist = model._get_distr(
                            self.patch,
                            past_target=torch.nan_to_num(t)[..., None],
                            past_observed_target=mask[..., None],
                            past_is_pad=torch.zeros(t.shape, dtype=torch.bool),
                        )
                    q = quantiles(parameters(compact_distribution(model, dist)), self.taus)
                elif self.name == "chronos-2":
                    q = (
                        torch.cat(
                            self.pipe.predict(
                                t[:, None, :],
                                prediction_length=h,
                                batch_size=batch,
                                cross_learning=False,
                            ),
                            0,
                        )[:, self.qidx]
                        .numpy()
                        .transpose(0, 2, 1)
                    )
                else:
                    q = (
                        self.pipe.predict(t, prediction_length=h)[:, self.qidx]
                        .numpy()
                        .transpose(0, 2, 1)
                    )
            assert q.shape == (len(t), h, 3) and np.isfinite(q).all()
            outputs.append(q)
        return np.concatenate(outputs)

    def anchored(self, context, observed, h, canonical_end=None):
        """Forecast from the last observed slot, preserving absolute target time.

        Assumes a shared observation boundary within this batch. For repeated
        queries with different final timestamps, set a fixed canonical_end.
        Interior gaps remain missing. Empty histories are rejected.
        """
        observed = np.asarray(observed, bool)
        last = np.max(np.where(observed, np.arange(observed.shape[1]), -1), axis=1)
        if (last < 0).any() or not np.all(last == last[0]):
            raise ValueError("Requires common nonempty observation boundary")
        end = int(last[0] + 1)
        gap = context.shape[1] - end
        forecast_h = gap + h if canonical_end is None else canonical_end
        if forecast_h < gap + h:
            raise ValueError("Canonical endpoint precedes requested target")
        q = self.predict(context[:, :end], forecast_h, observed[:, :end])
        return q[:, gap : gap + h]
