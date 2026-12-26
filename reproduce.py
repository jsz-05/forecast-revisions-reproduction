"""Recompute reported summaries and plots from the bundled case-level metrics."""

from pathlib import Path
import copy
import hashlib
import json
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from case_metrics import (
    summarize_pair,
    summarize_distribution,
    summarize_scores,
    summarize_moirai,
)


def close(actual, expected, path=""):
    if isinstance(actual, dict):
        for k, v in actual.items():
            close(v, expected[k], path + "/" + k)
    elif isinstance(actual, list):
        assert len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected)):
            close(a, b, path + "/" + str(i))
    elif isinstance(actual, (float, int)):
        assert np.isclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=False), (
            path,
            actual,
            expected,
        )
    else:
        assert actual == expected, (path, actual, expected)


def main():
    start = time.perf_counter()
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    for name, sha in manifest.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, (
            "Changed release file: " + name
        )
    result = ROOT / "results"
    result.mkdir(exist_ok=True)
    expected = {
        p.name: json.loads(p.read_text()) for p in (ROOT / "cached/reported").glob("*.json")
    }
    updated = copy.deepcopy(expected)
    archive = np.load(ROOT / "cached/case_metrics.npz", allow_pickle=False)
    records = json.loads((ROOT / "cached/index.json").read_text())
    for record in records:
        data = {k: archive[record["key"] + "_" + k] for k in record["fields"]}
        options = record["options"].copy()
        selected = options.pop("select", None)
        extract = options.pop("extract", [])
        merge = options.pop("merge", False)
        series = options.pop("series", None)
        kind = record["kind"]
        if kind in ["pair", "pair_series"]:
            value = summarize_pair(data, **options)
        elif kind == "distribution":
            value = summarize_distribution(data)
        elif kind == "scores":
            value = summarize_scores(data, **options)
        elif kind == "moirai":
            value = summarize_moirai(data, **options)
        else:
            raise ValueError(kind)
        if selected:
            value = {k: value[k] for k in selected}
        for k in extract:
            value = value[k]
        if kind == "pair_series":
            value = {
                "series": series,
                "pinball_relative_change": value["pinball_relative_change"]["mean"],
                "drift": value["quantile_drift_width"]["mean"],
                "coverage_native": value["coverage_native"]["mean"],
            }
        old = expected[record["file"]]
        new = updated[record["file"]]
        for k in record["path"][:-1]:
            old = old[k]
            new = new[k]
        key = record["path"][-1]
        close(value, old[key], record["file"] + "/" + str(record["path"]))
        if merge:
            new[key].update(value)
        else:
            new[key] = value
    # Gaussian expected loss can be checked directly from synthetic forecasts.
    from scipy.stats import norm

    gaussian = []
    for path in (ROOT / "cached").glob("oracle_*.npz"):
        z = np.load(path, allow_pickle=False)
        taus = np.array([0.1, 0.5, 0.9])

        def risk(q):
            t = (q - 100) / 4
            return (4 * norm.pdf(t) + (q - 100) * (norm.cdf(t) - taus)).mean(-1)

        values = {
            "anchor_expected_pinball": float(risk(z["original"]).mean()),
            "native_expected_pinball": float(risk(z["native"]).mean()),
        }
        close(values, expected[path.with_suffix(".json").name], path.name)
        gaussian.append(path.name)
    corrected = np.load(ROOT / "cached/interface_forecasts.npz", allow_pickle=False)
    assert corrected["reference"].shape == (4388, 8, 3)
    np.testing.assert_array_equal(corrected["reference"], corrected["corrected"])
    for name, value in updated.items():
        (result / name).write_text(json.dumps(value, indent=2) + "\n")
    for script in [
        "report.py",
        "report_robustness.py",
        "pause_summary.py",
        "placeholder_summary.py",
    ]:
        subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT, check=True)
    from etf_reference import summarize as summarize_etf

    with np.load(ROOT / "cached/etf_reference.npz") as forecasts:
        etf = summarize_etf(forecasts)
    paused = etf["paused_level_vs_change"]
    assert paused["cases"] == 2736 and paused["flips_at_95"] == 2342
    assert paused["flips_at_99"] == 27 and round(paused["median_movement"], 2) == 11.22
    assert etf["original_level_vs_change"]["flips_at_95"] == 0
    assert etf["original_vs_paused_level"]["flips_at_95"] == 1551
    (result / "etf_reference.json").write_text(json.dumps(etf, indent=2) + "\n")
    verification = {
        "etf_reference_cases_checked": paused["cases"],
        "release_hashes_checked": len(manifest),
        "comparison_records_recomputed": len(records),
        "summary_files_recomputed": sorted({r["file"] for r in records}),
        "synthetic_forecast_files_checked": gaussian,
        "tolerance": {"rtol": 1e-12, "atol": 1e-12},
        "fresh_model_inference": False,
        "corrected_interface_cases_checked": len(corrected["rows"]),
        "pause_control_groups_checked": len(
            (ROOT / "cached/pause_reference.csv").read_text().splitlines()
        )
        - 1,
        "seconds": round(time.perf_counter() - start, 2),
    }
    (result / "replay_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
