"""Minimal uni2ts 2.0.0 input-interface regression, with no benchmark data.

Run in a uni2ts==2.0.0 environment:
    python minimal_moirai2_reproducer.py
Optional public prediction check with locally downloaded weights:
    python minimal_moirai2_reproducer.py --model-root models
The model root must contain Salesforce/moirai-2.0-R-small files in the
moirai-2.0-R-small subdirectory. See the pinned revision in the asset manifest.
"""

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
vendor = ROOT / "vendor/uni2ts2"
if vendor.exists():
    sys.path.insert(0, str(vendor))
import numpy as np
from uni2ts.transform.imputation import CausalMeanImputation
from gluonts.transform.feature import CausalMeanValueImputation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path)
    args = parser.parse_args()
    history = np.r_[np.arange(256, dtype=np.float32), np.full(8, np.nan, dtype=np.float32)]
    matrix = history[:, None]
    array_values = CausalMeanImputation()(matrix.copy())
    corrected_values = CausalMeanImputation()(matrix.T.copy()).T
    gluonts_values = CausalMeanValueImputation()(history.copy())[:, None]
    assert np.array_equal(corrected_values, gluonts_values)
    assert np.all(array_values[-8:] == 0)
    out = {
        "array_tail": array_values[-8:, 0].tolist(),
        "corrected_tail": corrected_values[-8:, 0].tolist(),
        "corrected_matches_gluonts": True,
    }
    if args.model_root:
        from moirai2_predictor import Moirai2Predictor

        pipe = Moirai2Predictor(args.model_root)
        x = history[None]
        corrected = pipe.predict(x, 8, interface="corrected_array")
        reference = pipe.predict(x, 8, interface="gluonts")
        original = pipe.predict(x, 8, interface="array")
        error = float(np.abs(corrected - reference).max())
        assert error < 1e-4
        out.update(
            {
                "corrected_forecast_max_error_vs_gluonts": error,
                "original_array_forecast_max_error_vs_gluonts": float(
                    np.abs(original - reference).max()
                ),
            }
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
