"""Archive public Yahoo daily data and prepare a transparent ETF wealth panel."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ["SPY", "IWM", "QQQ", "EFA", "EEM", "XLF"]


def main(root=ROOT, symbols=None):
    root = Path(root)
    symbols = SYMBOLS if symbols is None else symbols
    raw = root / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    frames = []
    for symbol in symbols:
        path = raw / f"{symbol}.json"
        if not path.exists():
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
            params = dict(
                period1=int(datetime(2006, 1, 1, tzinfo=timezone.utc).timestamp()),
                period2=int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp()),
                interval="1d",
                events="div,splits",
                includeAdjustedClose="true",
            )
            response = requests.get(
                url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=45
            )
            response.raise_for_status()
            payload = response.json()
            assert payload["chart"]["error"] is None
            path.write_bytes(response.content)
        payload = json.loads(path.read_text())["chart"]["result"][0]
        zone = payload["meta"]["exchangeTimezoneName"]
        dates = (
            pd.to_datetime(payload["timestamp"], unit="s", utc=True)
            .tz_convert(zone)
            .tz_localize(None)
            .normalize()
        )
        quote = payload["indicators"]["quote"][0]
        adj = payload["indicators"]["adjclose"][0]["adjclose"]
        f = pd.DataFrame(
            {
                "date": dates,
                "symbol": symbol,
                "close": quote["close"],
                "adj_close": adj,
                "volume": quote["volume"],
            }
        )
        valid = (
            np.isfinite(f.close) & np.isfinite(f.adj_close) & (f.close > 0) & (f.adj_close > 0)
        )
        removed = f.loc[~valid, "date"].astype(str).tolist()
        f = f.loc[valid].copy()
        assert not f.date.duplicated().any()
        assert f.date.is_monotonic_increasing
        assert len(f) > 4500
        f["log_wealth"] = np.log(f.adj_close)
        frames.append(f)
        records.append(
            dict(
                symbol=symbol,
                rows=len(f),
                start=str(f.date.min().date()),
                end=str(f.date.max().date()),
                removed_dates=removed,
                timezone=zone,
                dividends=len(payload.get("events", {}).get("dividends", {})),
                splits=payload.get("events", {}).get("splits", {}),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        print(symbol, len(f), flush=True)
    panel = pd.concat(frames, ignore_index=True)
    panel.to_csv(root / "data/etf_panel.csv", index=False)
    info = dict(
        source="Yahoo Finance chart endpoint, public unauthenticated daily data",
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        requested_start="2006-01-01",
        requested_end_exclusive="2026-11-01",
        target="Origin-relative vendor dividend/split-adjusted wealth ratios",
        raw_files=records,
        panel_sha256=hashlib.sha256((root / "data/etf_panel.csv").read_bytes()).hexdigest(),
    )
    (root / "data/etf_source_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    args = parser.parse_args()
    main(args.data_root, args.symbols)
