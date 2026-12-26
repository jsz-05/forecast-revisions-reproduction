"""Independent window reconstruction and checks on every new inference cache."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "data/air-quality"
    manifest = json.loads((folder / "manifest.json").read_text())
    assert (
        hashlib.sha256((folder / "uci501.zip").read_bytes()).hexdigest()
        == manifest["archive_sha256"]
    )
    tables = {}
    for record in manifest["files"]:
        path = folder / record["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        frame = pd.read_csv(path)
        frame.index = pd.to_datetime(frame[["year", "month", "day", "hour"]])
        tables[frame.station.iloc[0]] = frame
    meta = pd.read_csv(folder / "windows.csv")
    data = np.load(folder / "windows.npz")
    seen = set()
    for i, row in enumerate(meta.itertuples()):
        date = pd.Timestamp(row.origin)
        assert date.year == 2016 and date.hour == 0
        key = (row.series, row.origin)
        assert key not in seen
        seen.add(key)
        frame = tables[row.station]
        t = frame.index.get_loc(date)
        context = frame[row.pollutant].iloc[t - 256 : t].to_numpy(float)
        target = frame[row.pollutant].iloc[t : t + 64].to_numpy(float)
        assert np.isfinite(context).all() and np.isfinite(target).all()
        assert frame.index[t + 63].year == 2016
        np.testing.assert_array_equal(data["context"][i], context.astype("float32"))
        np.testing.assert_array_equal(data["target"][i], target.astype("float32"))
        np.testing.assert_allclose(row.scale, np.abs(np.diff(context)).mean(), rtol=1e-12)
    assert len(meta) == sum(s["retained"] for s in manifest["exclusions"]) == 1667
    assert all(
        sum(s[k] for k in ["boundary", "missing_context", "missing_target", "retained"])
        == s["candidate_dates"]
        for s in manifest["exclusions"]
    )
    original = pd.read_csv(ROOT / "data/windows.csv")
    original_rows = np.flatnonzero(original.scope.eq("test"))
    caches = []
    for model in ["chronos-2", "chronos-bolt-small", "moirai-1.1-R-base", "moirai-2.0-R-small"]:
        for study, L, H, g in [
            ("air", 256, 16, 8),
            ("config", 128, 16, 8),
            ("config", 256, 32, 16),
        ]:
            path = ROOT / "results" / f"overnight_{study}_{model}_L{L}_H{H}_g{g}.npz"
            z = np.load(path)
            expected = np.arange(len(meta)) if study == "air" else original_rows
            np.testing.assert_array_equal(z["rows"], expected)
            for name in z.files:
                if name in ["rows", "taus"]:
                    continue
                a = z[name]
                h = H if name in ["anchor", "seasonal"] else H - g
                assert a.shape == (len(expected), h, 3) and np.isfinite(a).all()
            # Last real input is L-1; both forecast routes end at L+H-1.
            assert (L - 1) + H == (L + g - 1) + (H - g)
            caches.append(
                {
                    "file": path.name,
                    "cases": len(expected),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    repair = json.loads((ROOT / "results/moirai2_repair.json").read_text())
    assert repair["passed"] and repair["cases"] == 4388
    fixed = np.load(ROOT / "results/moirai2_corrected_array_test.npz")
    reference = np.load(ROOT / "results/replication_moirai2.npz")
    np.testing.assert_array_equal(fixed["rows"], reference["rows"])
    np.testing.assert_array_equal(fixed["quantiles"], reference["8"])
    results = json.loads((ROOT / "results/overnight_analysis.json").read_text())
    # Independent pooled endpoint score reconstruction, then date aggregation.
    taus = np.array([0.1, 0.5, 0.9])
    for model in results["air"]:
        z = np.load(ROOT / "results" / f"overnight_air_{model}_L256_H16_g8.npz")
        for mode in ["anchor", "native", "forward_fill", "median_fill", "fresh", "seasonal"]:
            error = data["target"][:, 15, None] - z[mode][:, -1]
            raw = (
                np.where(error >= 0, taus * error, (taus - 1) * error).mean(1)
                / meta.scale.to_numpy()
            )
            mean = (
                pd.DataFrame({"date": meta.origin, "loss": raw})
                .groupby("date")
                .loss.mean()
                .mean()
            )
            np.testing.assert_allclose(
                mean, results["air"][model]["all"]["methods"][mode]["loss"], rtol=1e-12
            )
    out = {
        "passed": True,
        "air_windows_reconstructed": len(meta),
        "new_caches_checked": len(caches),
        "air_endpoint_scores_independently_recomputed": 24,
        "moirai2_repaired_forecasts_exact": 4388,
        "caches": caches,
    }
    (ROOT / "results/overnight_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print({k: v for k, v in out.items() if k != "caches"})


if __name__ == "__main__":
    main()
