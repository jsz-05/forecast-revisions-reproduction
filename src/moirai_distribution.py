"""Analytic CDF of the released Moirai affine four-component scalar mixture."""

import numpy as np
from scipy.special import expit
from scipy.stats import norm, t, nbinom


def cdf(parameters, x):
    x = np.asarray(x, dtype=float)
    base_shape = np.asarray(parameters["loc"]).shape
    # Additional trailing dimensions are quantile/grid dimensions.
    extra = max(0, x.ndim - len(base_shape))

    def v(name):
        a = np.asarray(parameters[name], dtype=np.float64)
        return a[(...,) + (None,) * extra]

    if np.any(v("scale") <= 0):
        raise ValueError("The Moirai CDF requires a positive affine scale")
    y = (x - v("loc")) / v("scale")
    c0 = t.cdf((y - v("student_loc")) / v("student_scale"), df=v("student_df"))
    c1 = norm.cdf((y - v("normal_loc")) / v("normal_scale"))
    # Torch NB counts failures before total_count successes and uses a
    # failure probability sigmoid(logits); scipy uses the success probability.
    count = np.floor(y)
    # Inverting an affine transform can round an exact lattice point just below
    # its integer index. Compare in observation coordinates to preserve F(x),
    # including at an atom and at the immediately preceding float.
    finite_count = np.isfinite(count)
    count = count - (finite_count & (x < v("loc") + v("scale") * count))
    count = count + (finite_count & (x >= v("loc") + v("scale") * (count + 1)))
    c2 = nbinom.cdf(count, v("nb_count"), expit(-v("nb_logits")))
    # Work in log coordinates rather than exp(lognormal_loc), which can overflow
    # even for an otherwise representable CDF evaluation.
    with np.errstate(divide="ignore", invalid="ignore"):
        c3 = np.where(
            y > 0, norm.cdf((np.log(y) - v("lognormal_loc")) / v("lognormal_scale")), 0.0
        )
    # Categorical.sample uses multinomial, which normalizes its nonnegative
    # weights. Normalize in float64 as well (float32 probabilities may not sum
    # to exactly one when promoted to float64).
    weights = np.asarray(parameters["weights"], dtype=np.float64)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    out = np.zeros_like(y)
    for i, component in enumerate([c0, c1, c2, c3]):
        weight = weights[..., i][(...,) + (None,) * extra]
        out += weight * component
    return np.clip(out, 0.0, 1.0)


def quantiles(parameters, taus):
    taus = np.asarray(taus, dtype=np.float64)
    if taus.ndim != 1 or not np.all(np.isfinite(taus) & (taus > 0) & (taus < 1)):
        raise ValueError("taus must be a one-dimensional array strictly between 0 and 1")
    loc = np.asarray(parameters["loc"], dtype=np.float64)
    scale = np.asarray(parameters["scale"], dtype=np.float64)
    low = np.broadcast_to((loc - 20 * scale)[..., None], loc.shape + (len(taus),)).copy()
    high = np.broadcast_to((loc + 20 * scale)[..., None], loc.shape + (len(taus),)).copy()
    for _ in range(1024):
        lbad = cdf(parameters, low) > taus
        hbad = cdf(parameters, high) < taus
        if not (lbad.any() or hbad.any()):
            break
        with np.errstate(over="ignore", invalid="ignore"):
            low = np.where(lbad, loc[..., None] - 2 * (loc[..., None] - low), low)
            high = np.where(hbad, loc[..., None] + 2 * (high - loc[..., None]), high)
        if not (np.isfinite(low).all() and np.isfinite(high).all()):
            raise OverflowError("A requested mixture quantile cannot be bracketed in float64")
    else:
        raise RuntimeError("Failed to bracket a requested mixture quantile")
    if not (np.all(cdf(parameters, low) <= taus) and np.all(cdf(parameters, high) >= taus)):
        raise RuntimeError("Invalid mixture quantile bracket")
    for _ in range(64):
        mid = 0.5 * low + 0.5 * high
        less = cdf(parameters, mid) < taus
        low = np.where(less, mid, low)
        high = np.where(less, high, mid)
    return high


def subset(parameters, indices):
    return {k: v[indices] for k, v in parameters.items()}
