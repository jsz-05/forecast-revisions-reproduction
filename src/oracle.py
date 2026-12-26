"""Score a fixed target whose conditional distribution is known exactly."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]


def expected_loss(quantiles, levels):
    """Sixteen independent unit-variance steps give a standard deviation of four."""
    z = (quantiles - 100) / 4
    loss = 4 * norm.pdf(z) + (quantiles - 100) * (norm.cdf(z) - levels)
    return loss.mean(axis=-1)


def run_gaussian_check(predict, levels, tag, *, include_regret=True):
    rng = np.random.default_rng(2026111801)
    walks = np.cumsum(rng.normal(size=(512, 256)), axis=1)
    history = (walks - walks[:, -1:] + 100).astype(np.float32)
    paused = np.pad(history, ((0, 0), (0, 8)), constant_values=np.nan)
    original = predict(history, 16)[:, -1]
    revised = predict(paused, 8)[:, -1]

    oracle = 100 + 4 * norm.ppf(levels)
    optimal = float(expected_loss(oracle, levels))
    before = expected_loss(original, levels)
    after = expected_loss(revised, levels)
    delta = after - before
    draws = rng.integers(0, len(history), size=(2000, len(history)))
    summary = {
        "contexts": len(history),
        "oracle_expected_pinball": optimal,
        "anchor_expected_pinball": float(before.mean()),
        "native_expected_pinball": float(after.mean()),
        "native_minus_anchor": float(delta.mean()),
        "ci95": np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
    }
    arrays = {"context": history, "original": original, "native": revised}
    # The primary experiment also reports the excess loss over the known optimum.
    if include_regret:
        arrays["oracle"] = oracle
        summary.update(
            {
                "model": tag,
                "oracle_quantiles": oracle.tolist(),
                "anchor_regret": float(before.mean() - optimal),
                "native_regret": float(after.mean() - optimal),
                "law": "Independent standard-normal increments from 100, horizon 16, pause 8",
                "new_information": 0,
            }
        )
    results = ROOT / "results"
    np.savez_compressed(results / f"oracle_{tag}.npz", **arrays)
    (results / f"oracle_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    from predictor import Predictor

    model = Predictor(args.model)
    run_gaussian_check(model.predict, model.taus, args.model)


if __name__ == "__main__":
    main()
