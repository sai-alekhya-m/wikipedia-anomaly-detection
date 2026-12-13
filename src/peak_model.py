"""Shared candidate extraction and inference for the three boosted detectors.

Training and serving share candidate extraction, features and peak suppression.
Only Context Boost adds title and reference-population features.
The recovery and prominence features intentionally look ahead in the archive.
"""
from __future__ import annotations

import json
import math
from datetime import timedelta
from functools import lru_cache

import numpy as np

from archive import ROOT, START, DAYS
import context_model as cm

MODEL_PATH = ROOT / "results/peak_model.json"
METRICS_PATH = ROOT / "results/peak_metrics.json"
METHOD = "peak_boost"
LOCAL = "local_boost"
PATHS = {cm.METHOD: cm.PATH, METHOD: MODEL_PATH, LOCAL: ROOT / "results/local_model.json"}
VERSION = 1
FEATURES = (
    "log_views", "prior_days", "weekday", "prior_week", "prior_month",
    "prior_weekdays", "prior_sd", "month_z", "lift", "weekday_lift",
    "day_minus_1", "day_minus_2", "day_minus_3", "day_plus_1", "day_plus_2",
    "day_plus_3", "max_before", "max_after", "next_week", "next_month",
    "local_prominence", "asymmetry", "after_sd", "week_share", "age",
    "observed_before", "available_after", "month_ratio", "week_later",
    "global_mean", "global_sd", "to_high", "to_mean", "to_p95", "global_rank",
    "to_next_peak", "lift_rank", "max_lift_gap", "fraction_of_views",
    "global_prominence", "similar_peaks", "annual_repeat", "trend_shift",
)
LOCAL_COUNT = FEATURES.index("global_mean")


def rolling(values, window):
    """Sum over the preceding calendar window, excluding the current day."""
    prefix = np.r_[0.0, np.cumsum(values, dtype=float)]
    return prefix[:-1] - prefix[np.maximum(0, np.arange(len(values)) - window)]


def peak_features(values):
    """Accept -1 or NaN for missing days. Return peak offsets, X and daily baseline."""
    raw = np.asarray(values, dtype=float)
    seen = np.isfinite(raw) & (raw >= 0)
    counts = np.where(seen, raw, 0.0)
    logs = np.log1p(counts)
    n = len(counts)
    empty = (np.empty(0, dtype=int), np.empty((0, len(FEATURES)), dtype=np.float32))
    if not seen.any():
        return (*empty, np.full(n, np.nan))

    history = rolling(seen, 28)
    before = rolling(logs, 28) / np.maximum(history, 1)
    # Typical level = geometric mean of (views + 1), transformed back to counts.
    baseline = np.where(history >= 4, np.expm1(before), np.nan)
    left = np.r_[-1, raw[:-1]]
    right = np.r_[raw[1:], -1]
    peak = (seen & (raw >= 5) & (~np.isfinite(left) | (raw > left))
            & (~np.isfinite(right) | (raw >= right)))
    idx = np.flatnonzero(peak)
    if not len(idx):
        return (*empty, baseline)
    lift = logs - before

    def top(signal):
        return idx[np.argsort(-signal[idx], kind="stable")[:32]]

    # Include extreme absolute counts as well as smaller, unexpected jumps.
    i = np.union1d(top(logs), top(lift))
    x = logs[i]
    avg = before[i]
    sigma = np.maximum(0, rolling(logs**2, 28)[i] / np.maximum(history[i], 1) - avg**2)**0.5
    offsets = np.arange(1, 29)
    with_gaps = np.pad(np.where(seen, logs, np.nan), (56, 370), constant_values=np.nan)
    past = with_gaps[i[:, None] + 56 - offsets]
    future = with_gaps[i[:, None] + 56 + offsets]
    weekdays = with_gaps[i[:, None] + 56 - 7 * np.arange(1, 9)]

    def mean(a):
        return np.nansum(a, axis=1) / np.maximum(np.isfinite(a).sum(axis=1), 1)

    def largest(a):
        return np.where(np.isfinite(a), a, 0).max(axis=1)

    prev7 = mean(past[:, :7])
    next7 = mean(future[:, :7])
    next28 = mean(future)
    weekday = mean(weekdays)
    max_before = largest(past[:, 2:])
    max_after = largest(future[:, 2:])
    start = np.flatnonzero(seen)[0]
    observed = logs[seen]
    global_sd = observed.std()
    global_mean = observed.mean()
    peak_order = np.sort(logs[idx])
    lift_order = np.sort(lift[idx])
    other = np.where(np.abs(i[:, None] - idx) > 3, logs[idx], -1)
    annual = np.column_stack([
        with_gaps[i[:, None] + 56 + np.arange(362, 370)],
        with_gaps[np.maximum(i[:, None] - np.arange(362, 370), -1) + 56],
    ])
    area = np.nansum(np.expm1(np.column_stack((past[:, :3], future[:, :3]))), axis=1)
    diffs = [x - a[:, k] for a in (past, future) for k in range(3)]
    matrix = np.column_stack([
        x, history[i], (i + 6) % 7, prev7, avg, weekday, sigma,
        lift[i] / np.maximum(0.12, sigma), lift[i], x - weekday, *diffs,
        x - max_before, x - max_after, next7, next28,
        x - np.maximum(max_before, max_after), next7 - prev7,
        np.maximum(0, mean(future**2) - next28**2)**0.5,
        counts[i] / (counts[i] + area), i - start,
        np.cumsum(seen)[i] - 1, np.isfinite(future).sum(axis=1), next28 - avg,
        x - largest(future[:, 5:9]),
        np.full(len(i), global_mean), np.full(len(i), global_sd),
        x - peak_order[-1], x - global_mean, x - np.percentile(observed, 95),
        len(idx) - np.searchsorted(peak_order, x, side="right"),
        x - other.max(axis=1), len(idx) - np.searchsorted(lift_order, lift[i], side="right"),
        lift[i] - lift_order[-1], counts[i] / counts.sum(),
        (x - global_mean) / max(0.12, global_sd), (other >= x[:, None] - 0.69).sum(axis=1),
        x - largest(annual), next28 - global_mean,
    ])
    # Explicit missing lag sentinel lies outside the log-count range.
    return i, np.nan_to_num(matrix, nan=-32.0).astype(np.float32), baseline


def suppress(indices, scores, gap):
    """Keep the highest scoring peak in each neighborhood, breaking ties by date."""
    if not gap:
        return np.arange(len(scores))
    keep = np.ones(len(scores), dtype=bool)
    for j in np.argsort(-scores, kind="stable"):
        if keep[j]:
            keep[np.abs(indices - indices[j]) <= gap] = False
            keep[j] = True
    return np.flatnonzero(keep)


@lru_cache(maxsize=3)
def load_model(method=METHOD):
    model = json.loads(PATHS[method].read_text(encoding="utf-8"))
    expected = FEATURES[:LOCAL_COUNT] if method == LOCAL else FEATURES
    if method == cm.METHOD:
        expected = FEATURES + cm.EXTRA
    if model["version"] != VERSION or tuple(model["features"]) != expected:
        raise ValueError("Peak model and features differ. Rebuild with python src/train_peaks.py.")
    return model


def predict(model, matrix):
    """Evaluate numeric binary trees exported as data, without unpickling Python."""
    output = np.full(len(matrix), model["intercept"], dtype=float)
    for tree in model["trees"]:
        for j, row in enumerate(matrix):
            k = 0
            while len(tree[k]) > 1:
                feature, threshold, left, right = tree[k]
                k = left if float(row[feature]) <= threshold else right
            output[j] += tree[k][0]
    return 1 / (1 + np.exp(-output))


def score_points(points, method=METHOD, *, title="", reference=None, profile="balanced"):
    if not points:
        return []
    first = points[0][0]
    # Keep calendar weekdays aligned even for a page first observed midweek.
    start = min(START, first - timedelta(days=(first.weekday() + 1) % 7))
    size = DAYS if method == cm.METHOD else (points[-1][0] - start).days + 1
    values = np.full(size, -1.0)
    for day, count, observed in points:
        if observed:
            values[(day - start).days] = count
    i, matrix, baseline = peak_features(values)
    model = load_model(method)
    threshold = model["threshold"]
    if method == cm.METHOD:
        if reference is None:
            raise ValueError("Context Boost requires the training reference.")
        matrix = np.column_stack([matrix, cm.extra_features(title, values, i, reference)])
        threshold = model["profiles"][profile]
    scores = predict(model, matrix)
    keep = suppress(i, scores, model["gap"])
    flagged = set(i[keep[scores[keep] >= threshold]])
    by_day = dict(zip(i, scores))
    output = []
    for day, count, observed in points:
        if not observed:
            continue
        j = (day - start).days
        level = float(baseline[j]) if math.isfinite(baseline[j]) else None
        output.append({
            "date": day, "views": count, "seasonal_median": level,
            "fold": count / level if level else None,
            "score": float(by_day[j]) if j in by_day else None, "flagged": j in flagged,
            "baseline_kind": "trailing_28" if level is not None else "short_history",
        })
    return output
