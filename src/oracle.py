"""Exact expected pinball scores under a known Gaussian random-walk law."""

from pathlib import Path
import argparse
import json
import numpy as np
from scipy.stats import norm
from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(2026111801)
    x = np.cumsum(rng.normal(size=(512, 256)), axis=1)
    x = x - x[:, -1:] + 100
    x = x.astype(np.float32)
    pipe = Predictor(args.model)
    old = pipe.predict(x, 16)[:, -1]
    xx = np.pad(x, ((0, 0), (0, 8)), constant_values=np.nan)
    new = pipe.predict(xx, 8)[:, -1]
    oracle = 100 + 4 * norm.ppf(pipe.taus)

    def expected(q):
        z = (q - 100) / 4
        return (4 * norm.pdf(z) + (q - 100) * (norm.cdf(z) - pipe.taus)).mean(-1)

    oldrisk = expected(old)
    newrisk = expected(new)
    optimal = float(expected(oracle))
    ri = rng.integers(0, len(x), size=(2000, len(x)))
    delta = newrisk - oldrisk
    out = {
        "model": args.model,
        "contexts": len(x),
        "oracle_quantiles": oracle.tolist(),
        "oracle_expected_pinball": optimal,
        "anchor_expected_pinball": float(oldrisk.mean()),
        "native_expected_pinball": float(newrisk.mean()),
        "native_minus_anchor": float(delta.mean()),
        "ci95": np.quantile(delta[ri].mean(1), [0.025, 0.975]).tolist(),
        "anchor_regret": float(oldrisk.mean() - optimal),
        "native_regret": float(newrisk.mean() - optimal),
        "law": "independent standard-normal increments, current state 100, horizon 16, noninformative pause of 8 steps",
        "new_information": 0,
    }
    np.savez_compressed(
        ROOT / "results" / f"oracle_{args.model}.npz",
        context=x,
        original=old,
        native=new,
        oracle=oracle,
    )
    (ROOT / "results" / f"oracle_{args.model}.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
