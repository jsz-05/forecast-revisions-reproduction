"""Case-level sufficient statistics for replay without redistributing source data.

The exporter computes these arrays from forecasts and observations. Replay uses
only errors, interval changes, coverage indicators, and anonymous date labels.
"""

import numpy as np
import pandas as pd

from analyze_gaps import block_indices, describe, pinball


def pair_metrics(old, new, y, meta):
    if old.ndim == 2:
        old, new, y = old[:, None, :], new[:, None, :], y[:, None]
    scale = meta.scale.to_numpy()[:, None]
    width = old[:, :, 2] - old[:, :, 0]
    newwidth = new[:, :, 2] - new[:, :, 0]
    if np.any(width <= 0) or np.any(newwidth < 0):
        raise ValueError("Nonpositive interval width")
    result = {
        "origin": meta.origin.to_numpy(dtype=str),
        "quantile_drift_width": abs(new - old).mean((1, 2)) / width.mean(1),
        "median_drift_width": abs(new[:, :, 1] - old[:, :, 1]).mean(1) / width.mean(1),
        "width_ratio": newwidth.mean(1) / width.mean(1),
        "pinball_original": (pinball(old, y) / scale).mean(1),
        "pinball_native": (pinball(new, y) / scale).mean(1),
    }
    result["pinball_difference"] = result["pinball_native"] - result["pinball_original"]
    for name, q in [("original", old), ("native", new)]:
        result["coverage_" + name] = ((y >= q[:, :, 0]) & (y <= q[:, :, 2])).mean(1)
        result["mae_" + name] = (abs(y - q[:, :, 1]) / scale).mean(1)
        ws = (
            (q[:, :, 2] - q[:, :, 0])
            + 10 * np.maximum(q[:, :, 0] - y, 0)
            + 10 * np.maximum(y - q[:, :, 2], 0)
        )
        result["interval_score_" + name] = (ws / scale).mean(1)
    threshold = meta.threshold.to_numpy()
    low = meta.direction.eq("lower").to_numpy()
    for name, q in [("original", old), ("native", new)]:
        result["alert_" + name] = np.where(
            low, q[:, -1, 0] <= threshold, q[:, -1, 2] >= threshold
        )
    result["alert_flip"] = (result["alert_original"] != result["alert_native"]).astype(float)
    return result


def summarize_pair(data, block):
    meta = pd.DataFrame({"origin": data["origin"]})
    indices = block_indices(meta.origin.nunique(), block)
    result = {
        k: describe(v, meta, indices)
        for k, v in data.items()
        if k not in ["origin", "alert_original", "alert_native"]
    }
    frame = (
        pd.DataFrame(
            {
                "origin": data["origin"],
                "old": data["pinball_original"],
                "new": data["pinball_native"],
            }
        )
        .groupby("origin", sort=True)
        .mean()
    )
    a, b = frame.old.to_numpy(), frame.new.to_numpy()
    result["pinball_relative_change"] = {
        "mean": float(b.mean() / a.mean() - 1),
        "ci95": np.quantile(
            b[indices].mean(1) / a[indices].mean(1) - 1, [0.025, 0.975]
        ).tolist(),
    }
    for name in ["original", "native"]:
        result["alert_" + name] = float(data["alert_" + name].mean())
    result.update(cases=len(meta), origins=meta.origin.nunique(), block_length=block)
    return result


def distribution_metrics(old, new, scale):
    width = old[:, 2] - old[:, 0]
    delta = abs(new - old).mean(1)
    valid = width > 0
    drift = np.full(len(width), np.nan, dtype=delta.dtype)
    drift[valid] = delta[valid] / width[valid]
    return {
        "drift": drift,
        "standardized_width": width / scale,
        "change_observed_scale": delta / scale,
        "positive_width": valid,
        "anchor_crossing": (np.diff(old, axis=1) < 0).any(1),
        "native_crossing": (np.diff(new, axis=1) < 0).any(1),
    }


def summarize_distribution(data):
    valid = data["positive_width"]
    d = data["drift"][valid]
    width = data["standardized_width"][valid]
    cutoff = np.quantile(width, 0.05)
    return {
        "cases": len(valid),
        "nonpositive_anchor_widths": int((~valid).sum()),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "p90": float(np.quantile(d, 0.9)),
        "fraction_gt_10pct": float((d > 0.1).mean()),
        "fraction_gt_50pct": float((d > 0.5).mean()),
        "mean_excluding_narrowest_5pct": float(d[width >= cutoff].mean()),
        "median_change_observed_scale": float(np.median(data["change_observed_scale"])),
        "anchor_crossings": int(data["anchor_crossing"].sum()),
        "native_crossings": int(data["native_crossing"].sum()),
    }


def score_metrics(q, y, meta):
    scale = meta.scale.to_numpy()
    return {
        "origin": meta.origin.to_numpy(dtype=str),
        "floor": scale <= 1.000001e-8,
        **{"loss_" + k: pinball(v, y) / scale for k, v in q.items()},
        **distribution_metrics(q["anchor"], q["native"], scale),
    }


def summarize_scores(data, block=7, calendar=False, per_series=False):
    loss = {k[5:]: v for k, v in data.items() if k.startswith("loss_")}
    if per_series:
        a, b = loss["anchor"], loss["native"]
        return {
            "cases": len(a),
            "anchor_loss": float(a.mean()),
            "native_loss": float(b.mean()),
            "relative_change": float(b.mean() / a.mean() - 1),
            "revision_distribution": summarize_distribution(data),
        }
    frame = pd.DataFrame(loss, index=pd.to_datetime(data["origin"])).groupby(level=0).mean()
    observed_dates = len(frame)
    if calendar:
        frame = frame.reindex(pd.date_range("2016-01-01", "2016-12-31", freq="D"))
    indices = block_indices(len(frame), block)
    a = frame["anchor"].to_numpy()
    out = {
        "cases": len(data["origin"]),
        "observed_dates": observed_dates,
        "block_length": block,
        "scale_floor_cases": int(data["floor"].sum()),
        "bootstrap_axis": "calendar_days_2016" if calendar else "retained_origins",
        "anchor_loss": float(np.nanmean(a)),
        "methods": {},
    }
    for method in loss:
        b = frame[method].to_numpy()
        relative = np.nanmean(b[indices], axis=1) / np.nanmean(a[indices], axis=1) - 1
        assert np.isfinite(relative).all()
        out["methods"][method] = {
            "loss": float(np.nanmean(b)),
            "relative_change": float(np.nanmean(b) / np.nanmean(a) - 1),
            "ci95": np.quantile(relative, [0.025, 0.975]).tolist(),
        }
    out["revision_distribution"] = summarize_distribution(data)
    return out


def moirai_metrics(a, b, y, meta):
    scale = meta.scale.to_numpy()
    return {
        "origin": meta.origin.to_numpy(dtype=str),
        "old": pinball(a, y) / scale,
        "new": pinball(b, y) / scale,
        "context_drift": abs(b - a).mean(1) / scale,
        "width_drift": abs(b - a).mean(1) / (a[:, 2] - a[:, 0]),
        "old_crossing": a[:, 2] <= a[:, 0],
        "new_crossing": b[:, 2] < b[:, 0],
    }


def summarize_moirai(data, block):
    meta = pd.DataFrame({"origin": data["origin"]})
    indices = block_indices(meta.origin.nunique(), block)
    frame = (
        pd.DataFrame({"origin": data["origin"], "a": data["old"], "b": data["new"]})
        .groupby("origin", sort=True)
        .mean()
    )
    a, b = frame.a.to_numpy(), frame.b.to_numpy()
    return {
        "pinball_original": describe(data["old"], meta, indices),
        "pinball_native": describe(data["new"], meta, indices),
        "pinball_relative_change": {
            "mean": float(b.mean() / a.mean() - 1),
            "ci95": np.quantile(
                b[indices].mean(1) / a[indices].mean(1) - 1, [0.025, 0.975]
            ).tolist(),
        },
        "quantile_drift_context_scale": describe(data["context_drift"], meta, indices),
        "quantile_drift_width": describe(data["width_drift"], meta, indices),
        "outer_crossings_original": int(data["old_crossing"].sum()),
        "outer_crossings_native": int(data["new_crossing"].sum()),
        "cases": len(meta),
    }
