"""Diagnostic intervention: zero unobserved coordinates AFTER normalization.

Native Moirai excludes missing coordinates from its scaler but projects their
normalized dummy values. These hooks change only those projected coordinates.
The released weights, attention, scaler, prediction mask and head are untouched.
"""

from contextlib import contextmanager

import torch


@contextmanager
def neutral_missing_coordinates(module):
    current = {}

    def capture(mod, args, kwargs):
        mask = kwargs.get("observed_mask", args[1] if len(args) > 1 else None)
        if mask is None:
            raise ValueError("Missing observed_mask")
        current["observed_mask"] = mask

    def neutral(mod, args):
        values, patch_size = args
        mask = current["observed_mask"]
        assert values.shape == mask.shape
        return torch.where(mask, values, torch.zeros_like(values)), patch_size

    a = module.register_forward_pre_hook(capture, with_kwargs=True)
    b = module.in_proj.register_forward_pre_hook(neutral)
    try:
        yield
    finally:
        a.remove()
        b.remove()
