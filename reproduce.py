"""Rebuild paper tables and figures from the released scores, without model weights."""

import hashlib
import json
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from case_metrics import (
    summarize_distribution,
    summarize_moirai,
    summarize_pair,
    summarize_scores,
)
from etf_reference import summarize as summarize_etf
from oracle import expected_loss

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cached"
RESULTS = ROOT / "results"
TOLERANCE = {"rtol": 1e-12, "atol": 1e-12}


def verify_release():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    for name, expected in manifest.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Changed release file: {name}")
    return len(manifest)


def check_fields(actual, expected, path):
    """Compare the recomputed fields. Some reference files also contain model diagnostics."""
    if isinstance(actual, dict):
        for key, value in actual.items():
            check_fields(value, expected[key], f"{path}/{key}")
    elif isinstance(actual, list):
        assert len(actual) == len(expected), path
        for index, value in enumerate(actual):
            check_fields(value, expected[index], f"{path}/{index}")
    elif isinstance(actual, (float, int)):
        assert np.isclose(actual, expected, **TOLERANCE), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)


def summarize_record(record, archive):
    """Each index entry identifies the case arrays and the comparison they support."""
    prefix = record["key"] + "_"
    data = {field: archive[prefix + field] for field in record["fields"]}
    options = record["options"].copy()
    select = options.pop("select", None)
    extract = options.pop("extract", [])
    series = options.pop("series", None)
    options.pop("merge", None)

    kind = record["kind"]
    if kind in ("pair", "pair_series"):
        value = summarize_pair(data, **options)
    elif kind == "distribution":
        value = summarize_distribution(data)
    elif kind == "scores":
        value = summarize_scores(data, **options)
    elif kind == "moirai":
        value = summarize_moirai(data, **options)
    else:
        raise ValueError(f"Unknown comparison: {kind}")

    if select:
        value = {field: value[field] for field in select}
    for field in extract:
        value = value[field]
    if kind == "pair_series":
        return {
            "series": series,
            "pinball_relative_change": value["pinball_relative_change"]["mean"],
            "drift": value["quantile_drift_width"]["mean"],
            "coverage_native": value["coverage_native"]["mean"],
        }
    return value


def replay_scores():
    reference = {p.name: json.loads(p.read_text()) for p in (CACHE / "reported").glob("*.json")}
    summaries = deepcopy(reference)
    records = json.loads((CACHE / "index.json").read_text())
    with np.load(CACHE / "case_metrics.npz") as archive:
        for record in records:
            value = summarize_record(record, archive)
            # Paths include dataset names, model names and sometimes a series index.
            expected = reference[record["file"]]
            parent = summaries[record["file"]]
            for part in record["path"][:-1]:
                parent = parent[part]
                expected = expected[part]
            key = record["path"][-1]
            check_fields(value, expected[key], f"{record['file']}/{record['path']}")
            if record["options"].get("merge"):
                parent[key].update(value)
            else:
                parent[key] = value

    for name, result in summaries.items():
        (RESULTS / name).write_text(json.dumps(result, indent=2) + "\n")
    return records


def check_gaussian_forecasts():
    levels = np.array([0.1, 0.5, 0.9])
    checked = []
    for path in sorted(CACHE.glob("oracle_*.npz")):
        expected = json.loads((CACHE / "reported" / path.with_suffix(".json").name).read_text())
        with np.load(path) as forecasts:
            values = {
                "anchor_expected_pinball": float(
                    expected_loss(forecasts["original"], levels).mean()
                ),
                "native_expected_pinball": float(
                    expected_loss(forecasts["native"], levels).mean()
                ),
            }
        check_fields(values, expected, path.name)
        checked.append(path.name)
    return checked


def check_moirai2():
    with np.load(CACHE / "interface_forecasts.npz") as forecasts:
        assert forecasts["reference"].shape == (4388, 8, 3)
        np.testing.assert_array_equal(forecasts["reference"], forecasts["corrected"])
        return len(forecasts["rows"])


def check_etf_alerts():
    with np.load(CACHE / "etf_reference.npz") as forecasts:
        etf = summarize_etf(forecasts)
    paused = etf["paused_level_vs_change"]
    assert paused["cases"] == 2736 and paused["flips_at_95"] == 2342
    assert paused["flips_at_99"] == 27 and round(paused["median_movement"], 2) == 11.22
    assert etf["original_level_vs_change"]["flips_at_95"] == 0
    assert etf["original_vs_paused_level"]["flips_at_95"] == 1551
    (RESULTS / "etf_reference.json").write_text(json.dumps(etf, indent=2) + "\n")
    return paused["cases"]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all numerical checks are enabled.")
    start = time.perf_counter()
    count = verify_release()
    RESULTS.mkdir(exist_ok=True)
    records = replay_scores()
    gaussian = check_gaussian_forecasts()
    corrected = check_moirai2()
    cases = check_etf_alerts()

    for script in (
        "report.py",
        "report_robustness.py",
        "pause_summary.py",
        "placeholder_summary.py",
    ):
        subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT, check=True)

    verification = {
        "etf_reference_cases_checked": cases,
        "release_hashes_checked": count,
        "comparison_records_recomputed": len(records),
        "summary_files_recomputed": sorted({r["file"] for r in records}),
        "synthetic_forecast_files_checked": gaussian,
        "tolerance": TOLERANCE,
        "fresh_model_inference": False,
        "corrected_interface_cases_checked": corrected,
        "pause_control_groups_checked": len(
            (CACHE / "pause_reference.csv").read_text().splitlines()
        )
        - 1,
        "seconds": round(time.perf_counter() - start, 2),
    }
    report = json.dumps(verification, indent=2)
    (RESULTS / "replay_verification.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
