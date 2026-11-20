"""Retain Moirai's scalar forecast coordinates for sampling or CDF inversion.

The network, normalization, and mixture components are unchanged.
The vendor samples independent scalar distributions over all
packed context/forecast tokens and all 128 patch coordinates, then discards
almost all draws. We select the same forecast parameters before sampling.
This preserves the predictive law, but not a seed's individual random draws.

Deliberately limited to fixed-patch, univariate, covariate-free Moirai 1.1.
Independent vendor-law checks are provided in src/moirai_sample_check.py.
"""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf-cache"))

import torch
from torch.distributions import Categorical, LogNormal, Normal, StudentT
from uni2ts.distribution._base import AffineTransformed
from uni2ts.distribution.mixture import Mixture
from uni2ts.distribution.negative_binomial import NegativeBinomial


COMPONENT_PARAMS = {
    StudentT: ("df", "loc", "scale"),
    Normal: ("loc", "scale"),
    NegativeBinomial: ("total_count", "logits"),
    LogNormal: ("loc", "scale"),
}


def _check_model(model):
    h = model.hparams
    if (not isinstance(h.patch_size, int) or h.target_dim != 1
            or h.feat_dynamic_real_dim != 0 or h.past_feat_dynamic_real_dim != 0):
        raise ValueError("Requires fixed-patch univariate Moirai without covariates")
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("Only CPU sampling has been validated")
    if model.training:
        raise ValueError("Call model.eval() before inference")


def _selector(model, distribution):
    """Select exactly the coordinates kept by vendor _format_preds."""
    shape = distribution.batch_shape
    if distribution.event_shape or len(shape) != 3:
        raise ValueError(f"Expected scalar (batch, token, patch) distribution, got {shape}")
    p = model.hparams.patch_size
    start = model.context_token_length(p)
    end = start + model.prediction_token_length(p)
    if end > shape[-2] or p > shape[-1]:
        raise ValueError("Packed distribution does not match forecast layout")

    def select(value):
        value = torch.as_tensor(value).expand(shape)
        return value[..., start:end, :p].reshape(shape[0], -1)[
            ..., :model.hparams.prediction_length
        ]

    return select


def compact_distribution(model, packed):
    """Return the vendor's scalar forecast mixture with discarded axes removed."""
    _check_model(model)
    if type(packed) is not AffineTransformed or type(packed.base_dist) is not Mixture:
        raise TypeError("Expected the Moirai 1.1 affine-transformed scalar mixture")
    select = _selector(model, packed)
    base = packed.base_dist
    components = []
    for component in base.components:
        cls = type(component)
        if cls not in COMPONENT_PARAMS or component.event_shape:
            raise TypeError(f"Unsupported mixture component: {cls}")
        params = {name: select(getattr(component, name))
                  for name in COMPONENT_PARAMS[cls]}
        components.append(cls(**params, validate_args=False))
    logits = torch.stack([select(x) for x in base.weights.logits.unbind(-1)], -1)
    weights = Categorical(logits=logits, validate_args=False)
    # Preserve the original sampler probabilities exactly. Categorical otherwise
    # renormalizes already-normalized logits, introducing avoidable roundoff.
    # probs is a public lazy property used by Categorical.sample and Mixture.mean.
    weights.probs = torch.stack([select(x) for x in base.weights.probs.unbind(-1)], -1)
    mixture = Mixture(weights, components, validate_args=False)
    return AffineTransformed(mixture, loc=select(packed.loc),
                             scale=select(packed.scale), validate_args=False)


@torch.inference_mode()
def forecast_samples(model, past_target, past_observed_target, past_is_pad,
                     num_samples=None):
    """Drop-in CPU samples shaped (batch, samples, prediction_length)."""
    _check_model(model)
    if past_target.ndim != 3 or past_target.shape[-1] != 1:
        raise ValueError("past_target must have shape (batch, context, 1)")
    if any(x.device.type != "cpu" for x in
           (past_target, past_observed_target, past_is_pad)):
        raise ValueError("Inputs must be on CPU")
    packed = model._get_distr(model.hparams.patch_size, past_target,
                             past_observed_target, past_is_pad)
    compact = compact_distribution(model, packed)
    n = model.hparams.num_samples if num_samples is None else num_samples
    if not isinstance(n, int) or n < 1:
        raise ValueError("num_samples must be a positive integer")
    return compact.sample(torch.Size([n])).movedim(0, 1)


