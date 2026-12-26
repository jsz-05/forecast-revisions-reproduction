"""Download two public benchmark CSVs from the dataset authors."""

import hashlib
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def download_electricity():
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    records = []
    expected = {
        x["file"]: x["sha256"]
        for x in json.loads((ROOT / "asset_manifest.json").read_text())["data"]
    }
    for name in ["ETTh1", "ETTh2"]:
        url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"
        path = ROOT / "data" / f"{name}.csv"
        if not path.exists():
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            if not r.content.startswith(b"date,"):
                raise ValueError("Unexpected CSV header")
            path.write_bytes(r.content)
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected[path.name]:
            raise ValueError(f"Source hash differs from the recorded experiment: {path.name}")
        records.append(
            {
                "file": path.name,
                "url": url,
                "bytes": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
            }
        )
    (ROOT / "data/download_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


def download_air_quality():
    folder = ROOT / "data/air-quality"
    folder.mkdir(parents=True, exist_ok=True)
    air = json.loads((ROOT / "provenance/air_quality_manifest.json").read_text())
    path = folder / "uci501.zip"
    if not path.exists():
        response = requests.get(air["download_url"], timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != air["archive_sha256"]:
            raise ValueError("Air-quality source hash differs")
        path.write_bytes(response.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == air["archive_sha256"]
    print("Verified the Beijing air-quality archive")


def main():
    download_electricity()
    download_air_quality()


if __name__ == "__main__":
    main()
