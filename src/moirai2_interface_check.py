"""Check public interface preprocessing and official predictor equivalence."""

from pathlib import Path
import sys
import os
import json

ROOT = Path(__file__).resolve().parents[1]
vendor = ROOT / "vendor/uni2ts2"
if vendor.exists():
    sys.path.insert(0, str(vendor))
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import numpy as np
import pandas as pd
from uni2ts.model.moirai2 import Moirai2Module, Moirai2Forecast
from uni2ts.transform.imputation import CausalMeanImputation
from gluonts.transform.feature import CausalMeanValueImputation


def main():
    torch.set_num_threads(4)
    module = Moirai2Module.from_pretrained(
        str(Path(os.environ.get("MOIRAI2_MODEL_ROOT", ROOT / "models")) / "moirai-2.0-R-small")
    ).eval()
    model = Moirai2Forecast(
        prediction_length=8,
        context_length=264,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
        module=module,
    ).eval()
    example = np.r_[np.arange(256, dtype="float32"), np.full(8, np.nan, dtype="float32")]
    array = CausalMeanImputation()(example[:, None].copy())[-8:, 0]
    reference = CausalMeanValueImputation()(example.copy())[-8:]
    meta = pd.read_csv(ROOT / "data/windows.csv")
    rows = np.concatenate(
        [
            np.flatnonzero(meta.scope.eq("dev") & meta.dataset.eq(ds))[:1]
            for ds in ["ETF", "ETTh1", "ETTh2"]
        ]
    )
    paused = np.pad(
        np.load(ROOT / "data/windows.npz")["context"][rows],
        ((0, 0), (0, 8)),
        constant_values=np.nan,
    )
    data = [{"target": v.copy(), "start": pd.Period("2000-01-01", freq="D")} for v in paused]
    transformed = list(model.get_default_transform().apply(data, is_train=False))
    v = torch.tensor(np.array([a["target"].T for a in transformed]))
    observed = torch.tensor(
        np.array([a["observed_target"].T for a in transformed]), dtype=torch.bool
    )
    with torch.inference_mode():
        q = model(
            past_target=v,
            past_observed_target=observed,
            past_is_pad=torch.zeros(v.shape[:2], dtype=torch.bool),
        ).numpy()
    predictions = list(
        model.create_predictor(batch_size=3, device="cpu").predict(
            [{"target": v.copy(), "start": pd.Period("2000-01-01", freq="D")} for v in paused]
        )
    )
    public = np.array([a.forecast_array for a in predictions])
    max_error = float(abs(public - q).max())
    assert max_error < 1e-4
    out = {
        "array_api_imputed_tail": array.tolist(),
        "gluonts_imputed_tail": reference.tolist(),
        "toy_history": "0 through 255, followed by 8 NaNs",
        "create_predictor_vs_transform_forward_max_error": max_error,
        "development_rows": rows.tolist(),
        "passed": True,
    }
    (ROOT / "results/moirai2_interface_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
