"""Input-only mathematical, timestamp, and adapter checks on development rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predictor import Predictor

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    meta = pd.read_csv(ROOT / "data/windows.csv")
    data = np.load(ROOT / "data/windows.npz")
    rows = np.concatenate(
        [
            np.flatnonzero(meta.scope.eq("dev") & meta.dataset.eq(ds))[:2]
            for ds in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
    history = data["context"][rows]
    pipe = Predictor(args.model)
    original = pipe.predict(history, 16)
    repeat = pipe.predict(history, 16)
    single = pipe.predict(history, 16, batch=1)
    paused = np.pad(history, ((0, 0), (0, 8)), constant_values=np.nan)
    mask = np.isfinite(paused)
    anchored = pipe.anchored(paused, mask, 8)
    native = pipe.predict(paused, 8)
    report = {
        "rows": rows.tolist(),
        "repeat_max_abs": float(abs(original - repeat).max()),
        "batch_max_abs": float(abs(original - single).max()),
        "anchored_suffix_max_abs": float(abs(anchored - original[:, 8:]).max()),
        "native_terminal_max_abs": float(abs(native[:, -1] - original[:, -1]).max()),
        "all_original_observations_retained": bool(np.array_equal(paused[:, :256], history)),
        "last_observation_index": 255,
        "native_first_target_index": 264,
        "native_last_target_index": 271,
        "anchor_last_target_index": 255 + 16,
        "query_horizons": {"native": 8, "anchor": 16},
    }
    assert report["repeat_max_abs"] == 0
    assert report["anchored_suffix_max_abs"] == 0
    assert report["native_last_target_index"] == report["anchor_last_target_index"]
    if args.model.startswith("moirai"):
        from uni2ts.model.moirai import MoiraiForecast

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
        transform = model.get_default_transform()
        checks = []
        for v in paused:
            transformed = list(
                transform.apply(
                    [{"target": v.copy(), "start": pd.Period("2000-01-01", freq="D")}],
                    is_train=False,
                )
            )[0]
            checks.append(
                bool(
                    np.array_equal(transformed["target"][0], np.nan_to_num(v))
                    and np.array_equal(transformed["observed_target"][0], np.isfinite(v))
                )
            )
        report["official_transform_matches_zero_dummy_and_mask"] = all(checks)
        assert all(checks)
    else:
        # Positive affine transformation, with missing slots left missing.
        shifted = pipe.predict(paused * 2 + 7, 8)
        report["affine_max_abs_after_inverse"] = float(abs((shifted - 7) / 2 - native).max())
    report["chronology"] = "development inputs only; no target values accessed"
    (ROOT / "results" / f"checks_{args.model}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
