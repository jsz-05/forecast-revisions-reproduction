"""Construct the fixed external-domain cohort without inspecting any forecasts."""

import hashlib
import json
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/air-quality"


def read_stations(archive):
    raw_records = []
    tables = []
    with zipfile.ZipFile(archive) as outer:
        nested = [n for n in outer.namelist() if n.endswith(".zip")]
        assert len(nested) == 1
        with zipfile.ZipFile(BytesIO(outer.read(nested[0]))) as inner:
            for name in sorted(inner.namelist()):
                if not name.endswith(".csv") or Path(name).name.startswith("."):
                    continue
                blob = inner.read(name)
                df = pd.read_csv(BytesIO(blob))
                if "PM2.5" not in df:
                    continue
                assert df.station.nunique() == 1
                path = DATA / Path(name).name
                path.write_bytes(blob)
                raw_records.append(
                    {"file": path.name, "sha256": hashlib.sha256(blob).hexdigest()}
                )
                tables.append(df)
    assert len(tables) == 12
    return tables, raw_records


def main():
    archive = DATA / "uci501.zip"
    tables, raw_records = read_stations(archive)
    contexts, targets, records, exclusions = [], [], [], []
    for df in tables:
        dates = pd.to_datetime(df[["year", "month", "day", "hour"]])
        assert np.all(np.diff(dates.to_numpy()) == np.timedelta64(1, "h"))
        for pollutant in ["PM2.5", "PM10"]:
            values = df[pollutant].to_numpy(dtype=float)
            station = df.station.iloc[0]
            threshold = np.nanquantile(values[dates.dt.year.lt(2016)], 0.95)
            eligible = np.flatnonzero(dates.dt.year.eq(2016) & dates.dt.hour.eq(0))
            counts = {
                "series": f"{station}_{pollutant}",
                "candidate_dates": len(eligible),
                "boundary": 0,
                "missing_context": 0,
                "missing_target": 0,
                "retained": 0,
            }
            for origin in eligible:
                if (
                    origin < 256
                    or origin + 64 > len(values)
                    or dates.iloc[origin + 63].year != 2016
                ):
                    counts["boundary"] += 1
                    continue
                x, y = values[origin - 256 : origin], values[origin : origin + 64]
                if not np.isfinite(x).all():
                    counts["missing_context"] += 1
                    continue
                if not np.isfinite(y).all():
                    counts["missing_target"] += 1
                    continue
                records.append(
                    {
                        "dataset": "Beijing",
                        "series": counts["series"],
                        "station": station,
                        "pollutant": pollutant,
                        "origin": str(dates.iloc[origin]),
                        "threshold": threshold,
                        "direction": "upper",
                        "scale": max(np.abs(np.diff(x)).mean(), 1e-8),
                    }
                )
                contexts.append(x)
                targets.append(y)
                counts["retained"] += 1
            exclusions.append(counts)
    meta = pd.DataFrame(records)
    meta.to_csv(DATA / "windows.csv", index=False)
    np.savez_compressed(
        DATA / "windows.npz",
        context=np.array(contexts, dtype=np.float32),
        target=np.array(targets, dtype=np.float32),
    )
    manifest = {
        "source": "https://archive.ics.uci.edu/dataset/501/beijing",
        "download_url": "https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip",
        "citation": "Chen, S. (2017). Beijing Multi-Site Air Quality. UCI. doi:10.24432/C5RK5G.",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "files": raw_records,
        "contexts": 256,
        "future_buffer": 64,
        "cases": len(meta),
        "series": meta.series.nunique(),
        "dates": meta.origin.nunique(),
        "exclusions": exclusions,
        "caveat": "Complete-window retrospective cohort; synthetic pauses, not actual missingness events.",
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        meta.groupby("pollutant")
        .agg(
            cases=("origin", "size"), dates=("origin", "nunique"), series=("series", "nunique")
        )
        .to_string()
    )
    print(json.dumps({k: manifest[k] for k in ["cases", "series", "dates"]}, indent=2))


if __name__ == "__main__":
    main()
