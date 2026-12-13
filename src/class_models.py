#!/usr/bin/env python3
"""Stronger detectors built from the CSE 881 methods.

The seasonal-median score stays the anomaly signal. Around it:

- weekly exponential smoothing, the time-series baseline from class
- a ridge regression on lagged log views, the regression baseline
- k-means on the week-long shape of a rise, then distance to the nearest
  center (cluster analysis and similarity search)
- the share of recurring co-mentioned pages that are also high that day
  (association analysis on the Current Events link graph)
- an L2 logistic regression that combines those features

Weights are fit on train articles only. The decision threshold is chosen on
validation articles only. Test articles are scored after that choice is frozen.

A day can be flagged only when the seasonal detector already sees a real lift
(positive residual, at least 1.5x, robust z at least 2) and the view count is
not lower than the previous day. That second rule keeps a flat high period
from merging into one long spike, which would inflate the F1.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from datetime import date, timedelta
from pathlib import Path

import numpy as np

import detector as det
import evaluate as ev

ROOT = Path(__file__).resolve().parent.parent
EPOCH = date(2023, 1, 1)
N_DAYS = (date(2025, 12, 31) - EPOCH).days + 1
PAGEVIEWS = ROOT / "data" / "processed" / "pageviews_v2.csv.gz"
ARTICLES = ROOT / "data" / "raw" / "articles_v2.csv"
LABELS = ROOT / "data" / "processed" / "event_page_labels.csv"
LINKS = ROOT / "data" / "processed" / "event_article_links.csv"
SPLIT = ROOT / "data" / "processed" / "article_split.csv"
MODEL_PATH = ROOT / "results" / "class_model.json"
METRICS_PATH = ROOT / "results" / "class_metrics.json"
SPIKES_PATH = ROOT / "data" / "processed" / "class_spikes.csv"

FEATURE_NAMES = (
    "seasonal_z",
    "log_fold",
    "ridge_z",
    "ewma_z",
    "jump",
    "volatility",
    "log_views",
    "shape_rms",
    "neighbor_rate",
    "trend",
    "early",
    "rising",
)
LAG_SCALE = 5.0
RIDGE_LAMBDA = 25.0
LOGISTIC_LAMBDA = 4.0
SHAPE_LAGS = 7
N_CLUSTERS = 6
MAX_NEIGHBORS = 12
MIN_SHARED_DATES = 2
Z_STORE = 2.0
PROB_GRID = (0.35, 0.45, 0.55, 0.62, 0.70, 0.78, 0.86)
Z_FLOORS = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
EWMA_ALPHA = 0.35


def day_number(value):
    if isinstance(value, date):
        return (value - EPOCH).days
    year = int(value[0:4])
    month = int(value[5:7])
    day = int(value[8:10])
    return (date(year, month, day) - EPOCH).days


def weekday_ids():
    return np.array([(EPOCH + timedelta(days=index)).weekday() for index in range(N_DAYS)], dtype=np.int8)


WEEKDAY = weekday_ids()


def load_event_views(limit=None):
    """Dense daily views for event-cohort articles. Missing days stay NaN."""
    import pandas as pd

    articles = pd.read_csv(ARTICLES, keep_default_na=False)
    split_rows = pd.read_csv(SPLIT, keep_default_na=False)
    event = articles.loc[articles["cohort"] == "event", "article"].tolist()
    if limit:
        event = event[:limit]
    wanted = set(event)
    split = {
        row.article: row.split
        for row in split_rows.itertuples(index=False)
        if row.article in wanted
    }
    series = {article: np.full(N_DAYS, np.nan, dtype=np.float32) for article in event}
    seen = 0
    for chunk in pd.read_csv(
        PAGEVIEWS,
        compression="gzip",
        usecols=["article", "date", "views"],
        chunksize=1_000_000,
    ):
        seen += len(chunk)
        sub = chunk[chunk["article"].isin(wanted)]
        if sub.empty:
            print(f"read {seen:,} page-view rows", flush=True)
            continue
        indices = sub["date"].map(day_number).to_numpy()
        names = sub["article"].to_numpy()
        values = sub["views"].to_numpy(dtype=np.float32, copy=False)
        keep = (indices >= 0) & (indices < N_DAYS)
        for article, index, views in zip(names[keep], indices[keep], values[keep]):
            series[article][int(index)] = views
        print(f"read {seen:,} page-view rows", flush=True)
    populated = {article: values for article, values in series.items() if np.isfinite(values).any()}
    print(f"event articles with views: {len(populated):,}", flush=True)
    return populated, split


def load_label_index():
    labels = ev.prepare_labels(LABELS, ARTICLES)
    indexed = {}
    for article, days in labels["specific"].items():
        indexed[article] = {day_number(day) for day in days if 0 <= day_number(day) < N_DAYS}
    return labels, indexed


def build_neighbors(titles):
    """Pages co-mentioned on at least two different Current Events dates."""
    wanted = set(titles)
    groups = defaultdict(list)
    with LINKS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["resolved"] != "1":
                continue
            if row["date"] < "2023-01-01" or row["date"] > "2025-12-31":
                continue
            if row["article"] not in wanted:
                continue
            groups[(row["date"], row["item_index"])].append(row["article"])
    shared = defaultdict(set)
    for (day, _item), names in groups.items():
        unique = sorted(set(names))[:25]
        for left in range(len(unique)):
            for right in range(left + 1, len(unique)):
                pair = (unique[left], unique[right])
                shared[pair].add(day)
    adjacency = defaultdict(list)
    for (left, right), days in shared.items():
        if len(days) < MIN_SHARED_DATES:
            continue
        weight = len(days)
        adjacency[left].append((weight, right))
        adjacency[right].append((weight, left))
    neighbors = {}
    for article, edges in adjacency.items():
        edges.sort(reverse=True)
        kept = []
        seen = set()
        for _weight, other in edges:
            if other in seen:
                continue
            seen.add(other)
            kept.append(other)
            if len(kept) == MAX_NEIGHBORS:
                break
        if kept:
            neighbors[article] = kept
    linked = sum(len(items) for items in neighbors.values()) // 2
    print(f"co-mention edges kept: {linked:,}", flush=True)
    return neighbors


def design_matrix(logv, idx):
    """Lagged log views and weekday indicators for the rows in idx."""
    columns = [np.ones(len(idx), dtype=np.float64)]
    for lag in (1, 7, 14):
        shifted = idx - lag
        valid = shifted >= 0
        values = np.zeros(len(idx), dtype=np.float64)
        good = valid & np.isfinite(logv[np.clip(shifted, 0, None)])
        values[good] = logv[shifted[good]] / LAG_SCALE
        columns.append(values)
        columns.append((~good).astype(np.float64))
    weekday = WEEKDAY[idx]
    for code in range(6):
        columns.append((weekday == code).astype(np.float64))
    return np.column_stack(columns)


def fit_ridge(series, train_articles):
    width = 1 + 6 + 6
    xtx = np.zeros((width, width), dtype=np.float64)
    xty = np.zeros(width, dtype=np.float64)
    count = 0
    for article in train_articles:
        views = series[article]
        observed = np.isfinite(views)
        if observed.sum() < 30:
            continue
        logv = np.full(N_DAYS, np.nan, dtype=np.float64)
        logv[observed] = np.log1p(views[observed])
        idx = np.flatnonzero(observed)
        idx = idx[idx >= 1]
        if len(idx) == 0:
            continue
        matrix = design_matrix(logv, idx)
        target = logv[idx]
        xtx += matrix.T @ matrix
        xty += matrix.T @ target
        count += len(idx)
    penalty = np.eye(width) * RIDGE_LAMBDA
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(xtx + penalty, xty)
    print(f"ridge fit on {count:,} train days", flush=True)
    return beta


def ridge_prediction(logv, beta):
    idx = np.arange(N_DAYS)
    return design_matrix(logv, idx) @ beta


def median_of(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    if count % 2:
        return ordered[count // 2]
    return 0.5 * (ordered[count // 2 - 1] + ordered[count // 2])


def ewma_z_scores(logv, observed):
    """Per-weekday exponential smoothing residual, scaled by a trailing MAD."""
    level = np.full(N_DAYS, np.nan, dtype=np.float64)
    score = np.full(N_DAYS, np.nan, dtype=np.float64)
    for weekday in range(7):
        idx = np.arange(weekday, N_DAYS, 7)
        smoothed = None
        seen = 0
        residuals = deque(maxlen=8)
        for position in idx:
            if seen >= 4 and smoothed is not None:
                level[position] = smoothed
                residual = logv[position] - smoothed if observed[position] else np.nan
                if observed[position] and residuals:
                    center = median_of(residuals)
                    mad = median_of(abs(item - center) for item in residuals)
                    scale = mad if mad > 1e-9 else 0.1
                    score[position] = 0.6745 * (residual - center) / scale
            if observed[position]:
                value = float(logv[position])
                smoothed = value if smoothed is None else (1 - EWMA_ALPHA) * smoothed + EWMA_ALPHA * value
                if seen >= 4:
                    residuals.append(value - level[position] if np.isfinite(level[position]) else 0.0)
                seen += 1
    return level, score


def shape_window(logv, index):
    if index < SHAPE_LAGS - 1:
        return None
    window = logv[index - SHAPE_LAGS + 1: index + 1]
    if not np.isfinite(window).all():
        return None
    centered = window - np.median(window)
    return centered


def kmeans(samples, k, seed=7):
    rng = np.random.default_rng(seed)
    if len(samples) < k:
        raise RuntimeError(f"Need at least {k} event shapes to cluster, found {len(samples)}.")
    centers = samples[rng.choice(len(samples), size=k, replace=False)].copy()
    assignment = np.zeros(len(samples), dtype=np.int32)
    for _ in range(30):
        distances = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        updated = distances.argmin(axis=1)
        if np.array_equal(updated, assignment):
            break
        assignment = updated
        for cluster in range(k):
            members = samples[assignment == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
    return centers


def nearest_rms(window, centers):
    if window is None:
        return 2.0
    delta = centers - window
    return float(np.sqrt((delta * delta).mean(axis=1).min()))


def high_days_from_scored(scored):
    found = set()
    for row in scored:
        if row["residual"] > 0 and row["fold"] >= det.MIN_FOLD and row.get("weekday_gate", True):
            if row["score"] >= Z_STORE:
                found.add(day_number(row["date"]))
    return found


def featurize_article(views, beta, centers, neighbor_rate):
    """One row per day the seasonal detector can score."""
    points = []
    for index, value in enumerate(views):
        if np.isfinite(value):
            points.append((EPOCH + timedelta(days=int(index)), float(value), True))
    scored = det.score_series(points, threshold=-1e9, transform="log")
    observed = np.isfinite(views)
    logv = np.full(N_DAYS, np.nan, dtype=np.float64)
    logv[observed] = np.log1p(views[observed].astype(np.float64))
    prediction = ridge_prediction(logv, beta)
    ridge_resid = logv - prediction
    _level, ewma_score = ewma_z_scores(logv, observed)
    rows = []
    previous_views = None
    previous_index = None
    residual_window = deque(maxlen=28)
    ridge_window = deque(maxlen=28)
    for row in scored:
        index = day_number(row["date"])
        residual_window.append(row["residual"])
        if np.isfinite(ridge_resid[index]):
            ridge_window.append(float(ridge_resid[index]))
        volatility = median_of(abs(item) for item in residual_window) if residual_window else 0.1
        ridge_scale = median_of(abs(item) for item in ridge_window) if ridge_window else 0.1
        if ridge_scale < 1e-6:
            ridge_scale = 0.1
        ridge_z = float(ridge_resid[index]) / ridge_scale if np.isfinite(ridge_resid[index]) else 0.0
        jump = 0.0
        rising = 1.0
        if previous_views is not None and previous_index == index - 1:
            jump = float(logv[index] - math.log1p(previous_views))
            rising = 1.0 if row["views"] >= previous_views else 0.0
        trend = 0.0
        if index >= 28 and np.isfinite(ewma_score[index]) and np.isfinite(logv[index - 28]):
            trend = float(logv[index] - logv[index - 28])
        fold = row["fold"] if math.isfinite(row["fold"]) else 100.0
        record = {
            "index": index,
            "views": float(row["views"]),
            "score": float(row["score"]),
            "fold": float(fold),
            "residual": float(row["residual"]),
            "gate": bool(row.get("weekday_gate", True)),
            "rising": rising,
            "features": np.array([
                float(row["score"]),
                math.log(min(max(fold, 1e-3), 100.0)),
                float(np.clip(ridge_z, -8, 12)),
                float(ewma_score[index]) if np.isfinite(ewma_score[index]) else 0.0,
                float(np.clip(jump, -3, 5)),
                float(volatility),
                float(logv[index]),
                nearest_rms(shape_window(logv, index), centers) if centers is not None else 1.0,
                float(neighbor_rate[index]) if neighbor_rate is not None else 0.0,
                float(np.clip(trend, -4, 4)),
                1.0 if row["baseline_kind"] == "early_page" else 0.0,
                rising,
            ], dtype=np.float64),
        }
        rows.append(record)
        previous_views = row["views"]
        previous_index = index
    return rows, high_days_from_scored(scored)


def neighbor_rate_for(article, neighbors, high_days):
    linked = [other for other in neighbors.get(article, []) if other in high_days]
    rate = np.zeros(N_DAYS, dtype=np.float32)
    if not linked:
        return rate
    for other in linked:
        for index in high_days[other]:
            rate[index] += 1.0
    rate /= len(linked)
    return rate


def collect(series, split, beta, labels):
    """Score every event article once. Keep train samples and val/test candidates."""
    high_days = {}
    cached_rows = {}
    order = sorted(series)
    for count, article in enumerate(order, 1):
        rows, high = featurize_article(series[article], beta, centers=None, neighbor_rate=None)
        high_days[article] = high
        cached_rows[article] = [
            row for row in rows
            if row["gate"] and row["residual"] > 0 and row["fold"] >= det.MIN_FOLD and row["score"] >= Z_STORE
        ]
        if count % 1000 == 0 or count == len(order):
            print(f"scored {count:,}/{len(order):,} articles", flush=True)
    return high_days, cached_rows


def attach_context(cached_rows, series, high_days, neighbors, centers):
    """Fill shape distance and co-mention rate, which need the full corpus."""
    for article, rows in cached_rows.items():
        views = series[article]
        observed = np.isfinite(views)
        logv = np.full(N_DAYS, np.nan, dtype=np.float64)
        logv[observed] = np.log1p(views[observed].astype(np.float64))
        rate = neighbor_rate_for(article, neighbors, high_days)
        for record in rows:
            index = record["index"]
            record["features"][7] = nearest_rms(shape_window(logv, index), centers)
            record["features"][8] = float(rate[index])


def event_shapes(cached_rows, series, split, labels, cap=8000):
    samples = []
    for article, rows in cached_rows.items():
        if split.get(article) != "train":
            continue
        days = labels.get(article, set())
        if not days:
            continue
        views = series[article]
        observed = np.isfinite(views)
        logv = np.full(N_DAYS, np.nan, dtype=np.float64)
        logv[observed] = np.log1p(views[observed].astype(np.float64))
        for record in rows:
            if record["index"] not in days:
                continue
            if record["score"] < Z_STORE or record["fold"] < det.MIN_FOLD or record["residual"] <= 0:
                continue
            window = shape_window(logv, record["index"])
            if window is not None:
                samples.append(window)
            if len(samples) >= cap:
                break
        if len(samples) >= cap:
            break
    if len(samples) < N_CLUSTERS:
        raise RuntimeError("Not enough event shapes to cluster.")
    print(f"event shapes clustered: {len(samples):,}", flush=True)
    return kmeans(np.vstack(samples), N_CLUSTERS)


def is_candidate(record):
    return (
        record["gate"]
        and record["residual"] > 0
        and record["fold"] >= det.MIN_FOLD
        and record["score"] >= Z_STORE
        and record["rising"] >= 1
    )


def near_label(index, labels, window):
    for offset in range(-window, window + 1):
        if index + offset in labels:
            return True
    return False


def training_matrix(cached_rows, split, labels, seed=11):
    rng = np.random.default_rng(seed)
    positives = []
    hard = []
    mild = []
    for article, rows in cached_rows.items():
        if split.get(article) != "train":
            continue
        days = labels.get(article, ())
        for record in rows:
            if not is_candidate(record):
                continue
            if near_label(record["index"], days, 2):
                positives.append(record["features"])
            elif record["score"] >= 4.0:
                hard.append(record["features"])
            else:
                mild.append(record["features"])
    if len(positives) < 50:
        raise RuntimeError(f"Only {len(positives)} positive train days. Refusing to fit.")
    cap = min(len(positives) * 4, 80000)
    def take(pool):
        if len(pool) <= cap:
            return pool
        picked = rng.choice(len(pool), size=cap, replace=False)
        return [pool[int(index)] for index in picked]
    negatives = take(hard) + take(mild)
    features = np.vstack(positives + negatives)
    target = np.concatenate([
        np.ones(len(positives), dtype=np.float64),
        np.zeros(len(negatives), dtype=np.float64),
    ])
    print(
        f"logistic sample: {len(positives):,} event days, {len(negatives):,} other high days",
        flush=True,
    )
    return features, target


def standardize_fit(features):
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def apply_standard(features, mean, std):
    return (features - mean) / std


def fit_logistic(features, target):
    scaled = apply_standard(features, *standardize_fit(features)[:2])
    mean, std = standardize_fit(features)
    scaled = apply_standard(features, mean, std)
    design = np.column_stack([np.ones(len(scaled)), scaled])
    positive_rate = max(float(target.mean()), 1e-4)
    weights = np.where(target > 0.5, 0.5 / positive_rate, 0.5 / (1 - positive_rate))
    coeff = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.ones(design.shape[1]) * LOGISTIC_LAMBDA
    penalty[0] = 0.0
    for _ in range(40):
        eta = np.clip(design @ coeff, -15, 15)
        probability = 1.0 / (1.0 + np.exp(-eta))
        variance = np.maximum(probability * (1.0 - probability), 1e-5)
        weighted = weights * variance
        hessian = design.T @ (design * weighted[:, None])
        hessian.flat[:: design.shape[1] + 1] += penalty
        gradient = design.T @ (weights * (target - probability)) - penalty * coeff
        step = np.linalg.solve(hessian, gradient)
        coeff += step
        if np.max(np.abs(step)) < 1e-6:
            break
    return {"mean": mean, "std": std, "coeff": coeff}


def predict_probability(features, model):
    scaled = apply_standard(features, model["mean"], model["std"])
    design = np.column_stack([np.ones(len(scaled)), scaled])
    eta = np.clip(design @ model["coeff"], -15, 15)
    return 1.0 / (1.0 + np.exp(-eta))


def spikes_for(cached_rows, articles, accept, method):
    spikes = []
    for article in articles:
        flagged = []
        for record in cached_rows.get(article, []):
            if not accept(record):
                continue
            flagged.append({
                "date": EPOCH + timedelta(days=record["index"]),
                "views": record["views"],
                "score": record["score"] if method != "event_logistic" else record["probability"],
                "fold": record["fold"],
                "flagged": True,
                "baseline_kind": "rising_day",
            })
        spikes.extend(det.merge_spikes(article, flagged, method))
    return spikes


def score_split(spikes, labels, titles):
    events = {article: days for article, days in labels["specific"].items() if article in titles}
    metrics = ev.score_method(spikes, events, window=2)
    lengths = [int(spike["days"]) for spike in spikes if spike["article"] in titles]
    metrics["median_spike_days"] = float(np.median(lengths)) if lengths else 0.0
    metrics["max_spike_days"] = int(max(lengths)) if lengths else 0
    return metrics


def best_seasonal(cached_rows, labels, titles):
    ranked = []
    for threshold in Z_FLOORS:
        spikes = spikes_for(
            cached_rows,
            titles,
            lambda record, threshold=threshold: (
                record["gate"] and record["residual"] > 0 and record["fold"] >= det.MIN_FOLD
                and record["score"] >= threshold
            ),
            "seasonal_median",
        )
        ranked.append((threshold, score_split(spikes, labels, titles)))
    winner = max(ranked, key=lambda item: (item[1]["f1"], -abs(item[0] - 3.5)))
    return winner, {f"{threshold:.1f}": metrics for threshold, metrics in ranked}


def best_numeric(cached_rows, labels, titles, key, method, grid):
    ranked = []
    for threshold in grid:
        spikes = spikes_for(
            cached_rows,
            titles,
            lambda record, threshold=threshold, key=key: is_candidate(record) and record[key] >= threshold,
            method,
        )
        ranked.append((threshold, score_split(spikes, labels, titles)))
    winner = max(ranked, key=lambda item: item[1]["f1"])
    return winner, {str(threshold): metrics for threshold, metrics in ranked}


def best_logistic(cached_rows, labels, titles):
    ranked = []
    for floor in (2.0, 2.5, 3.0, 3.5):
        for probability in PROB_GRID:
            spikes = spikes_for(
                cached_rows,
                titles,
                lambda record, floor=floor, probability=probability: (
                    is_candidate(record)
                    and record["score"] >= floor
                    and record["probability"] >= probability
                ),
                "event_logistic",
            )
            metrics = score_split(spikes, labels, titles)
            ranked.append((floor, probability, metrics))
            if metrics["max_spike_days"] > 14:
                continue
    usable = [item for item in ranked if item[2]["max_spike_days"] <= 14] or ranked
    winner = max(usable, key=lambda item: item[2]["f1"])
    table = {
        f"z{floor:.1f}_p{probability:.2f}": metrics
        for floor, probability, metrics in ranked
    }
    return winner, table


def assign_probability(cached_rows, model):
    for rows in cached_rows.values():
        if not rows:
            continue
        matrix = np.vstack([record["features"] for record in rows])
        probabilities = predict_probability(matrix, model)
        for record, probability in zip(rows, probabilities):
            record["probability"] = float(probability)


def pack_model(beta, centers, logistic, neighbors, thresholds):
    return {
        "feature_names": list(FEATURE_NAMES),
        "ridge_beta": beta.tolist(),
        "shape_centers": centers.tolist(),
        "logistic_mean": logistic["mean"].tolist(),
        "logistic_std": logistic["std"].tolist(),
        "logistic_coeff": logistic["coeff"].tolist(),
        "neighbors": neighbors,
        "thresholds": thresholds,
        "rules": {
            "z_store": Z_STORE,
            "min_fold": det.MIN_FOLD,
            "rising_day": True,
            "train_split": "train",
            "validation_split": "validation",
            "test_untouched_until_score": True,
        },
    }


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_outputs(model, metrics, spikes):
    MODEL_PATH.write_text(json.dumps(json_ready(model)), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(json_ready(metrics), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MODEL_PATH}", flush=True)
    print(f"wrote {METRICS_PATH}", flush=True)
    if spikes:
        det.write_spikes(SPIKES_PATH, spikes)
        print(f"wrote {SPIKES_PATH}", flush=True)


def prepare(limit=None):
    series, split = load_event_views(limit=limit)
    labels, indexed = load_label_index()
    if limit:
        indexed = {article: days for article, days in indexed.items() if article in series}
    neighbors = build_neighbors(series)
    train_articles = [article for article in series if split.get(article) == "train"]
    beta = fit_ridge(series, train_articles)
    high_days, cached_rows = collect(series, split, beta, indexed)
    centers = event_shapes(cached_rows, series, split, indexed)
    print("adding shape distance and co-mention rate", flush=True)
    attach_context(cached_rows, series, high_days, neighbors, centers)
    features, target = training_matrix(cached_rows, split, indexed)
    mean, std = standardize_fit(features)
    logistic = fit_logistic(features, target)
    logistic["mean"] = mean
    logistic["std"] = std
    assign_probability(cached_rows, logistic)
    return series, split, labels, indexed, neighbors, beta, centers, logistic, cached_rows


def titles_for(split, cached_rows, name):
    return [article for article, group in split.items() if group == name and article in cached_rows]


def run(stage, limit=None):
    series, split, labels, indexed, neighbors, beta, centers, logistic, cached_rows = prepare(limit=limit)
    validation = set(titles_for(split, cached_rows, "validation"))
    test = set(titles_for(split, cached_rows, "test"))
    # Labels for articles with no downloaded views still count in recall.
    validation_titles = {article for article, group in split.items() if group == "validation" and article in indexed}
    test_titles = {article for article, group in split.items() if group == "test" and article in indexed}
    if limit:
        validation_titles &= set(series)
        test_titles &= set(series)
    print(f"validation event pages: {len(validation_titles):,}; test event pages: {len(test_titles):,}", flush=True)

    ridge_choice, logistic_choice, ewma_choice, _tables = sweep_validation(
        cached_rows, labels, validation_titles
    )
    seasonal_choice, seasonal_table = best_seasonal(cached_rows, labels, validation_titles)
    print(
        f"validation seasonal z={seasonal_choice[0]} F1={seasonal_choice[1]['f1']:.4f} "
        f"P={seasonal_choice[1]['precision']:.4f} R={seasonal_choice[1]['recall']:.4f}",
        flush=True,
    )
    print(
        f"validation ewma z={ewma_choice[0]} F1={ewma_choice[1]['f1']:.4f}",
        flush=True,
    )
    print(
        f"validation ridge z={ridge_choice[0]} F1={ridge_choice[1]['f1']:.4f}",
        flush=True,
    )
    print(
        f"validation logistic z={logistic_choice[0]} p={logistic_choice[1]} "
        f"F1={logistic_choice[2]['f1']:.4f} P={logistic_choice[2]['precision']:.4f} "
        f"R={logistic_choice[2]['recall']:.4f} max_days={logistic_choice[2]['max_spike_days']}",
        flush=True,
    )
    thresholds = {
        "ewma_seasonal": ewma_choice[0],
        "ridge_forecast": ridge_choice[0],
        "event_logistic_z": logistic_choice[0],
        "event_logistic_p": logistic_choice[1],
    }
    model = pack_model(beta, centers, logistic, neighbors, thresholds)
    metrics = {
        "scope": "Event-cohort pages. Thresholds chosen on validation only.",
        "class_methods": [
            "Weekly exponential smoothing (time series)",
            "Ridge regression on lagged log views (regression)",
            "K-means on rise shapes and nearest-center distance (clustering, similarity search)",
            "Recurring Current Events co-mentions (association / graph)",
            "L2 logistic regression (classification)",
        ],
        "validation_event_pages": {
            "seasonal_median": seasonal_choice[1],
            "ewma_seasonal": ewma_choice[1],
            "ridge_forecast": ridge_choice[1],
            "event_logistic": logistic_choice[2],
        },
        "validation_seasonal_sweep": seasonal_table,
        "chosen_on_validation": thresholds,
        "limit": limit,
    }
    if stage == "validate":
        write_outputs(model, metrics, [])
        return

    pieces = score_frozen(cached_rows, labels, test_titles, thresholds)
    metrics["test_event_pages"] = pieces
    spikes = []
    for method, _metrics in pieces.items():
        spikes.extend(method_spikes(cached_rows, test_titles, method, thresholds))
    write_outputs(model, metrics, spikes)
    for method, block in pieces.items():
        print(
            f"test {method}: P={block['precision']:.4f} R={block['recall']:.4f} F1={block['f1']:.4f}",
            flush=True,
        )


def record_value(record, name):
    return float(record["features"][FEATURE_NAMES.index(name)])


def sweep_validation(cached_rows, labels, titles):
    ewma_ranked = []
    ridge_ranked = []
    for threshold in Z_FLOORS:
        ewma_spikes = spikes_for(
            cached_rows,
            titles,
            lambda record, threshold=threshold: is_candidate(record) and record_value(record, "ewma_z") >= threshold,
            "ewma_seasonal",
        )
        ridge_spikes = spikes_for(
            cached_rows,
            titles,
            lambda record, threshold=threshold: is_candidate(record) and record_value(record, "ridge_z") >= threshold,
            "ridge_forecast",
        )
        ewma_ranked.append((threshold, score_split(ewma_spikes, labels, titles)))
        ridge_ranked.append((threshold, score_split(ridge_spikes, labels, titles)))
    ewma_choice = max(ewma_ranked, key=lambda item: item[1]["f1"])
    ridge_choice = max(ridge_ranked, key=lambda item: item[1]["f1"])
    logistic_choice, logistic_table = best_logistic(cached_rows, labels, titles)
    return ridge_choice, logistic_choice, ewma_choice, logistic_table


def method_spikes(cached_rows, titles, method, thresholds):
    if method == "ewma_seasonal":
        threshold = thresholds["ewma_seasonal"]
        return spikes_for(
            cached_rows,
            titles,
            lambda record, threshold=threshold: is_candidate(record) and record_value(record, "ewma_z") >= threshold,
            method,
        )
    if method == "ridge_forecast":
        threshold = thresholds["ridge_forecast"]
        return spikes_for(
            cached_rows,
            titles,
            lambda record, threshold=threshold: is_candidate(record) and record_value(record, "ridge_z") >= threshold,
            method,
        )
    floor = thresholds["event_logistic_z"]
    probability = thresholds["event_logistic_p"]
    return spikes_for(
        cached_rows,
        titles,
        lambda record, floor=floor, probability=probability: (
            is_candidate(record) and record["score"] >= floor and record["probability"] >= probability
        ),
        "event_logistic",
    )


def score_frozen(cached_rows, labels, titles, thresholds):
    output = {}
    for method in ("ewma_seasonal", "ridge_forecast", "event_logistic"):
        spikes = method_spikes(cached_rows, titles, method, thresholds)
        output[method] = score_split(spikes, labels, titles)
    seasonal = spikes_for(
        cached_rows,
        titles,
        lambda record: (
            record["gate"] and record["residual"] > 0 and record["fold"] >= det.MIN_FOLD and record["score"] >= 4.5
        ),
        "seasonal_median",
    )
    output["seasonal_median_at_4.5"] = score_split(seasonal, labels, titles)
    return output


def self_test():
    views = np.full(N_DAYS, np.nan, dtype=np.float32)
    views[:120] = 100.0
    views[100] = 4000.0
    points = [
        (EPOCH + timedelta(days=index), float(value), True)
        for index, value in enumerate(views[:120])
    ]
    scored = det.score_series(points, threshold=3.5, transform="log")
    flagged = [row["date"] for row in scored if row["flagged"]]
    if flagged != [EPOCH + timedelta(days=100)]:
        raise SystemExit(f"Seasonal self-test flagged {flagged}, expected only day 100.")
    beta = np.zeros(13)
    beta[0] = math.log1p(100)
    rows, _high = featurize_article(views, beta, centers=None, neighbor_rate=None)
    planted = [row for row in rows if row["index"] == 100]
    if not planted or planted[0]["score"] < 3.5 or planted[0]["fold"] < 10:
        raise SystemExit("Planted spike was not scored as a large lift.")
    separable = np.array([[0.0, 0.0], [0.2, -0.1], [3.0, 3.0], [2.5, 3.2]], dtype=np.float64)
    target = np.array([0.0, 0.0, 1.0, 1.0])
    # fit_logistic expects the saved mean to match the matrix it standardizes.
    mean, std = standardize_fit(separable)
    model = fit_logistic(separable, target)
    model["mean"] = mean
    model["std"] = std
    probabilities = predict_probability(separable, model)
    if probabilities[2] <= probabilities[0] or probabilities[3] <= probabilities[1]:
        raise SystemExit(f"Logistic self-test did not separate classes: {probabilities}")
    print("self-test passed", flush=True)


_RUNTIME = None


def load_runtime():
    global _RUNTIME
    if _RUNTIME is None:
        if not MODEL_PATH.is_file():
            raise RuntimeError("The class model has not been fit yet.")
        _RUNTIME = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        _RUNTIME["ridge_beta"] = np.array(_RUNTIME["ridge_beta"], dtype=np.float64)
        _RUNTIME["shape_centers"] = np.array(_RUNTIME["shape_centers"], dtype=np.float64)
        _RUNTIME["logistic_mean"] = np.array(_RUNTIME["logistic_mean"], dtype=np.float64)
        _RUNTIME["logistic_std"] = np.array(_RUNTIME["logistic_std"], dtype=np.float64)
        _RUNTIME["logistic_coeff"] = np.array(_RUNTIME["logistic_coeff"], dtype=np.float64)
    return _RUNTIME


def points_to_dense(points):
    dense = np.full(N_DAYS, np.nan, dtype=np.float32)
    for day, views, observed in points:
        if not observed:
            continue
        index = (day - EPOCH).days
        if 0 <= index < N_DAYS:
            dense[index] = views
    return dense


def score_points(points, neighbor_points, method):
    """Score one article with the frozen class model, for the website."""
    runtime = load_runtime()
    views = points_to_dense(points)
    high_days = {}
    for number, series in enumerate(neighbor_points):
        _rows, high = featurize_article(
            points_to_dense(series), runtime["ridge_beta"], runtime["shape_centers"], None,
        )
        high_days[number] = high
    rate = np.zeros(N_DAYS, dtype=np.float32)
    if high_days:
        for high in high_days.values():
            for index in high:
                rate[index] += 1.0
        rate /= len(high_days)
    rows, _high = featurize_article(views, runtime["ridge_beta"], runtime["shape_centers"], rate)
    if rows:
        matrix = np.vstack([record["features"] for record in rows])
        probabilities = predict_probability(matrix, {
            "mean": runtime["logistic_mean"],
            "std": runtime["logistic_std"],
            "coeff": runtime["logistic_coeff"],
        })
        for record, probability in zip(rows, probabilities):
            record["probability"] = float(probability)
    thresholds = runtime["thresholds"]
    flagged = []
    for record in rows:
        if method == "ewma_seasonal":
            keep = is_candidate(record) and record_value(record, "ewma_z") >= thresholds["ewma_seasonal"]
            score = record_value(record, "ewma_z")
        elif method == "ridge_forecast":
            keep = is_candidate(record) and record_value(record, "ridge_z") >= thresholds["ridge_forecast"]
            score = record_value(record, "ridge_z")
        elif method == "event_logistic":
            keep = (
                is_candidate(record)
                and record["score"] >= thresholds["event_logistic_z"]
                and record.get("probability", 0.0) >= thresholds["event_logistic_p"]
            )
            score = record.get("probability", 0.0)
        else:
            raise LookupError("Unknown class method.")
        if not keep:
            continue
        flagged.append({
            "date": EPOCH + timedelta(days=record["index"]),
            "views": record["views"],
            "seasonal_median": None,
            "baseline": None,
            "residual": record["residual"],
            "score": score,
            "fold": record["fold"],
            "flagged": True,
            "baseline_kind": "class_model",
        })
    # The chart needs every observed day, with flags marked on the scored rows.
    by_index = {record["index"]: record for record in rows}
    output = []
    for index, value in enumerate(views):
        if not np.isfinite(value):
            continue
        record = by_index.get(index)
        if record is None:
            output.append({
                "date": EPOCH + timedelta(days=index),
                "views": float(value),
                "seasonal_median": None,
                "baseline": None,
                "residual": 0.0,
                "score": 0.0,
                "fold": None,
                "flagged": False,
                "baseline_kind": "",
            })
            continue
        match = next((item for item in flagged if item["date"] == EPOCH + timedelta(days=index)), None)
        seasonal_views = math.expm1(math.log1p(record["views"]) - record["residual"])
        output.append({
            "date": EPOCH + timedelta(days=index),
            "views": float(value),
            "seasonal_median": None if seasonal_views < 0 else round(seasonal_views, 2),
            "baseline": None if seasonal_views < 0 else round(seasonal_views, 2),
            "residual": record["residual"],
            "score": match["score"] if match else record["score"],
            "fold": record["fold"],
            "flagged": match is not None,
            "baseline_kind": "class_model" if match else "",
        })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("validate", "all"), default="all")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Debug on the first N event articles. Not for reported scores.")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    run(args.stage, limit=args.limit or None)


if __name__ == "__main__":
    main()
