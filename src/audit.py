"""Independent checks of source windows, cached forecasts, and reported scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base"]


def main():
    for item in json.loads((ROOT / "asset_manifest.json").read_text())["data"]:
        assert (
            hashlib.sha256((ROOT / "data" / item["file"]).read_bytes()).hexdigest()
            == item["sha256"]
        )
    preparation = json.loads((ROOT / "data/preparation.json").read_text())
    assert (
        hashlib.sha256((ROOT / "data/etf_panel.csv").read_bytes()).hexdigest()
        == preparation["source_etf_sha256"]
    )
    m = pd.read_csv(ROOT / "data/windows.csv")
    z = np.load(ROOT / "data/windows.npz")
    x = z["context"]
    y = z["target"]
    assert len(m) == len(x) == len(y) == 6326 and x.shape[1] == 256 and y.shape[1] == 64
    assert np.isfinite(x).all() and np.isfinite(y).all()
    panel = pd.read_csv(ROOT / "data/etf_panel.csv")
    sources = {}
    for name, g in panel.groupby("symbol"):
        g = g.sort_values("date").reset_index(drop=True)
        sources[("ETF", name)] = (g.date.to_numpy(), g.adj_close.to_numpy())
    for ds in ["ETTh1", "ETTh2"]:
        data = pd.read_csv(ROOT / "data" / f"{ds}.csv")
        for col in data.columns[1:]:
            sources[(ds, col)] = (data.date.to_numpy(), data[col].to_numpy())
    for i, r in m.iterrows():
        dates, v = sources[(r.dataset, r.series)]
        j = int(np.flatnonzero(dates == r.origin)[0])
        if r.dataset == "ETF":
            a = v[j - 255 : j + 1] / v[j] * 100
            b = v[j + 1 : j + 65] / v[j] * 100
            assert str(dates[j + 64])[:4] <= ("2016" if r.scope == "dev" else "2025")
            threshold = 95
        else:
            a = v[j - 256 : j]
            b = v[j : j + 64]
            threshold = np.quantile(v[:8640], 0.95)
            lo, hi = (8640, 11520) if r.scope == "dev" else (11520, 14400)
            assert lo <= j < j + 64 <= hi
        np.testing.assert_allclose(x[i], a.astype("float32"), rtol=2e-7, atol=1e-6)
        np.testing.assert_allclose(y[i], b.astype("float32"), rtol=2e-7, atol=1e-6)
        np.testing.assert_allclose(
            r.scale, max(np.abs(np.diff(a)).mean(), 1e-8), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(r.threshold, threshold, rtol=1e-12, atol=1e-12)
    rows = np.flatnonzero(m.scope.eq("test"))
    expected = json.loads((ROOT / "results/gap_analysis.json").read_text())
    count = 0
    crossings = {}
    sort_changes = []
    for model in MODELS:
        pred = np.load(ROOT / "results" / f"gap_{model}_test_full.npz")
        np.testing.assert_array_equal(rows, pred["rows"])
        for g in [0, 1, 4, 8, 15]:
            q = pred[str(g)]
            assert q.shape == (4388, 16 - g, 3)
            assert np.isfinite(q).all() and np.all(q[:, :, 2] > q[:, :, 0])
            crossed = np.any(np.diff(q, axis=-1) < 0, axis=-1)
            crossings[f"{model}_gap{g}"] = {
                "all_timestamps": int(crossed.sum()),
                "terminal": int(crossed[:, -1].sum()),
            }
            count += q.size
        for ds in ["ETF", "ETTh1", "ETTh2"]:
            ix = m.iloc[rows].dataset.eq(ds).to_numpy()
            rr = rows[ix]
            for key, name in [("0", "pinball_original"), ("8", "pinball_native")]:
                q = pred[key][ix, -1]
                e = y[rr, 15, None] - q
                scores = ((np.array([0.1, 0.5, 0.9]) - (e < 0)) * e).mean(1) / m.iloc[
                    rr
                ].scale.to_numpy()
                # All datasets are balanced across dates, so direct case averaging must agree.
                ref = expected[model][ds]["8"]["terminal"][name]["mean"]
                assert abs(scores.mean() - ref) < 1e-11, (model, ds, name, scores.mean(), ref)
            sorted_scores = []
            for key in ["0", "8"]:
                q = np.sort(pred[key][ix, -1], axis=-1)
                e = y[rr, 15, None] - q
                sorted_scores.append(
                    float(
                        (
                            ((np.array([0.1, 0.5, 0.9]) - (e < 0)) * e).mean(1)
                            / m.iloc[rr].scale.to_numpy()
                        ).mean()
                    )
                )
            original_delta = expected[model][ds]["8"]["terminal"]["pinball_relative_change"][
                "mean"
            ]
            sort_changes.append(
                abs(100 * (sorted_scores[1] / sorted_scores[0] - 1 - original_delta))
            )
        for path in (ROOT / "results").glob(f"control_{model}_*.npz"):
            p = np.load(path)
            np.testing.assert_array_equal(p["rows"], rows)
            assert p["quantiles"].shape == (4388, 8, 3) and np.isfinite(p["quantiles"]).all()
            assert np.all(p["quantiles"][:, :, 2] > p["quantiles"][:, :, 0])

    # Integrate the pinball loss directly to check the Gaussian formula.
    def weighted_loss(y, level, quantile):
        return (level - (y < quantile)) * (y - quantile) * norm.pdf(y, 100, 4)

    for tau, q in zip([0.1, 0.5, 0.9], [91.0, 101.0, 110.0]):
        integral = quad(
            weighted_loss,
            60,
            140,
            args=(tau, q),
            points=[q],
            epsabs=1e-10,
        )[0]
        zz = (q - 100) / 4
        formula = 4 * norm.pdf(zz) + (q - 100) * (norm.cdf(zz) - tau)
        assert abs(integral - formula) < 1e-8
    checks = {}
    for model in MODELS:
        a = json.loads((ROOT / "results" / f"checks_{model}.json").read_text())
        assert a["repeat_max_abs"] == a["anchored_suffix_max_abs"] == 0
        assert a["batch_max_abs"] < 3e-5 and a["all_original_observations_retained"]
        checks[model] = a["batch_max_abs"]
    assert json.loads((ROOT / "results/moirai_sample_check.json").read_text())["passed"]
    # Newer-release extension, including the equality of all nonmissing inputs.
    secondary = {}
    replicas = {}
    for tag in ["moirai2", "moirai2_public_array"]:
        q = np.load(ROOT / "results" / f"replication_{tag}.npz")
        np.testing.assert_array_equal(q["rows"], rows)
        for mode in ["0", "8", "forward_fill", "median_fill", "fresh"]:
            assert (
                q[mode].shape == (4388, 16 if mode == "0" else 8, 3)
                and np.isfinite(q[mode]).all()
            )
        replicas[tag] = q
    for mode in ["0", "forward_fill", "median_fill", "fresh"]:
        assert np.array_equal(replicas["moirai2"][mode], replicas["moirai2_public_array"][mode])
    secondary["same_no_missing_forecasts"] = True
    secondary["official_predictor_agreement"] = json.loads(
        (ROOT / "results/moirai2_interface_check.json").read_text()
    )["create_predictor_vs_transform_forward_max_error"]
    assert secondary["official_predictor_agreement"] == 0
    follow = json.loads((ROOT / "results/moirai2_analysis.json").read_text())
    for interface, tag in [("gluonts", "moirai2"), ("array", "moirai2_public_array")]:
        for ds in ["ETF", "ETTh1", "ETTh2"]:
            ix = m.iloc[rows].dataset.eq(ds).to_numpy()
            rr = rows[ix]
            for mode, name in [("0", "pinball_original"), ("8", "pinball_native")]:
                qq = replicas[tag][mode][ix, -1]
                e = y[rr, 15, None] - qq
                score = (
                    ((np.array([0.1, 0.5, 0.9]) - (e < 0)) * e).mean(1)
                    / m.iloc[rr].scale.to_numpy()
                ).mean()
                assert abs(score - follow[interface][ds]["8"][name]["mean"]) < 1e-11
    out = {
        "passed": True,
        "source_windows_checked": len(m),
        "test_cases": len(rows),
        "cached_native_quantiles_checked": count,
        "independent_pinball_checks": 30,
        "oracle_integration_checks": 3,
        "batch_errors": checks,
        "timestamp_index_last_observation": 255,
        "timestamp_index_common_target": 271,
        "quantile_crossings": crossings,
        "maximum_primary_loss_change_due_to_sorting_pp": max(sort_changes),
        "moirai2": secondary,
    }
    (ROOT / "results/audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
