#!/usr/bin/env python3
"""Library baselines named in the proposal.

Rolling z-score is implemented here because it is a few lines and the
definition has to stay fixed: a day is flagged when it sits more than three
standard deviations above the previous 30 days.

Isolation Forest and STL residuals are the other two baselines. They are
imported from scikit-learn and statsmodels, and skipped with a message when
those libraries are not installed. The seasonal-median detector does not use
either library.

Isolation Forest only flags a day that is also above that article's median,
so a quiet day cannot count as a spike. STL fills holes of up to three days
and scores each remaining contiguous run, instead of dropping the article
because one day is missing.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

from detector import (
    SPIKES_PATH,
    find_pageviews,
    load_pageviews,
    merge_spikes,
    write_spikes,
)

ROLLING_WINDOW = 30
ROLLING_THRESHOLD = 3.0
STL_THRESHOLD = 3.0
SHORT_GAP = 3
BASELINE_PATH_NAME = "baseline_spikes.csv"


def collapse_observed(points):
    collapsed = {}
    for day, views, is_observed in points:
        if is_observed:
            collapsed[day] = views
    return sorted(collapsed.items())


def rolling_z_scores(points):
    observed = collapse_observed(points)
    scored = []
    values = [views for _day, views in observed]
    for index, (day, views) in enumerate(observed):
        window = values[max(0, index - ROLLING_WINDOW):index]
        if len(window) < ROLLING_WINDOW:
            continue
        mean = statistics.fmean(window)
        deviation = statistics.pstdev(window)
        score = 0.0 if deviation <= 1e-9 else (views - mean) / deviation
        fold = views / mean if mean > 1e-9 else None
        scored.append({
            "date": day,
            "views": views,
            "score": score,
            "fold": fold,
            "baseline": mean,
            "flagged": score >= ROLLING_THRESHOLD,
        })
    return scored


def stl_runs(observed):
    """Fill holes of up to three days, then split on anything longer."""
    if not observed:
        return []
    runs = [[(observed[0][0], observed[0][1], True)]]
    for index in range(1, len(observed)):
        previous_day, previous_views = observed[index - 1]
        day, views = observed[index]
        gap = (day - previous_day).days - 1
        if 1 <= gap <= SHORT_GAP:
            for step in range(1, gap + 1):
                weight = step / (gap + 1)
                filled_day = previous_day + timedelta(days=step)
                filled_views = previous_views + (views - previous_views) * weight
                runs[-1].append((filled_day, filled_views, False))
            runs[-1].append((day, views, True))
        elif gap > SHORT_GAP:
            runs.append([(day, views, True)])
        else:
            runs[-1].append((day, views, True))
    return runs


def stl_scores(points):
    try:
        import numpy as np
        from statsmodels.tsa.seasonal import STL
    except ImportError:
        print("statsmodels is not installed; STL baseline skipped")
        return None
    observed = collapse_observed(points)
    if len(observed) < 28:
        return []
    scored = []
    for run in stl_runs(observed):
        if len(run) < 28:
            continue
        values = np.asarray([views for _day, views, _observed in run], dtype=float)
        residual = np.asarray(STL(values, period=7, robust=True).fit().resid, dtype=float)
        observed_residual = [float(value) for value, (_day, _views, is_observed) in zip(residual, run) if is_observed]
        if not observed_residual:
            continue
        center = float(np.median(observed_residual))
        deviation = float(np.median(np.abs(np.asarray(observed_residual) - center))) or 1.0
        for (day, views, is_observed), value in zip(run, residual):
            if not is_observed:
                continue
            value = float(value)
            score = 0.6745 * (value - center) / deviation
            scored.append({
                "date": day,
                "views": views,
                "score": score,
                "baseline": views - value,
                "fold": views / (views - value) if views - value > 1e-9 else None,
                "flagged": score >= STL_THRESHOLD and value > 0,
            })
    return scored


def article_medians(series):
    medians = {}
    for article, points in series.items():
        values = [views for _day, views, is_observed in points if is_observed]
        if values:
            medians[article] = statistics.median(values)
    return medians


def isolation_rows(article, points):
    observed = collapse_observed(points)
    by_day = {day: views for day, views in observed}
    rows = []
    for index, (day, views) in enumerate(observed):
        if index < 7:
            continue
        lag1 = by_day.get(day - timedelta(days=1))
        lag7 = by_day.get(day - timedelta(days=7))
        if lag1 is None or lag7 is None:
            continue
        recent = [by_day[day - timedelta(days=offset)] for offset in range(1, 8) if (day - timedelta(days=offset)) in by_day]
        if len(recent) < 7:
            continue
        median = statistics.median(recent)
        mad = statistics.median(abs(value - median) for value in recent)
        rows.append((article, day, views, [
            views,
            math.log1p(views),
            day.weekday(),
            lag1,
            lag7,
            median,
            mad,
        ]))
    return rows


def isolation_forest_article(points):
    """Fit Isolation Forest on one article. Used by the prototype."""
    try:
        import numpy as np
        from sklearn.ensemble import IsolationForest
    except ImportError:
        return None
    rows = isolation_rows("article", points)
    if len(rows) < 30:
        return []
    values = [views for _day, views, is_observed in points if is_observed]
    median = statistics.median(values) if values else 0.0
    features = np.asarray([row[3] for row in rows], dtype=float)
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=-1)
    model.fit(features)
    scores = -model.decision_function(features)
    cutoff = float(np.quantile(scores, 0.99))
    scored = []
    for (_article, day, views, _features), score in zip(rows, scores):
        fold = views / median if median > 1e-9 else None
        scored.append({
            "date": day,
            "views": views,
            "score": float(score),
            "baseline": median,
            "fold": fold,
            "flagged": float(score) >= cutoff and views > median,
        })
    return scored


def isolation_forest_spikes(series, fit_articles=None):
    try:
        import numpy as np
        from sklearn.ensemble import IsolationForest
    except ImportError:
        print("scikit-learn is not installed; Isolation Forest baseline skipped")
        return []
    rng = np.random.default_rng(42)
    reservoir = []
    seen = 0
    for article, points in series.items():
        if fit_articles is not None and article not in fit_articles:
            continue
        for row in isolation_rows(article, points):
            seen += 1
            features = row[3]
            if len(reservoir) < 300_000:
                reservoir.append(features)
            else:
                slot = int(rng.integers(0, seen))
                if slot < 300_000:
                    reservoir[slot] = features
    if len(reservoir) < 30:
        raise ValueError("Isolation Forest needs at least 30 training feature rows.")
    fit_features = np.asarray(reservoir, dtype=float)
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42, n_jobs=-1)
    model.fit(fit_features)
    # Cutoff from the development sample only. Test rows are scored after this line.
    cutoff = float(np.quantile(-model.decision_function(fit_features), 0.99))
    medians = article_medians(series)
    spikes = []
    for article, points in series.items():
        rows = isolation_rows(article, points)
        if not rows:
            continue
        scores = -model.decision_function(np.asarray([row[3] for row in rows], dtype=float))
        median = medians.get(article, 0.0)
        scored = []
        for (_article, day, views, _features), score in zip(rows, scores):
            scored.append({
                "date": day,
                "views": views,
                "score": float(score),
                "fold": views / median if median > 1e-9 else None,
                "baseline": median,
                "flagged": float(score) >= cutoff and views > median,
            })
        spikes.extend(merge_spikes(article, scored, method="isolation_forest"))
    return spikes


def baseline_one(item):
    """Score rolling z-score and STL for one article. Runs in a worker process."""
    article, points = item
    spikes = list(merge_spikes(article, rolling_z_scores(points), method="rolling_z"))
    scored = stl_scores(points)
    if scored is None:
        return spikes, False
    spikes.extend(merge_spikes(article, scored, method="stl"))
    return spikes, True


def library_spikes(series, fit_articles=None):
    articles = sorted(series.items())
    spikes = []
    stl_available = True
    workers = min(8, os.cpu_count() or 1)
    # Submit a few batches at a time. Queuing every article pickles the whole
    # corpus into the worker queue and can exhaust memory on the v2 file.
    batch_size = workers * 4
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = 0
            for start in range(0, len(articles), batch_size):
                batch = articles[start:start + batch_size]
                futures = [pool.submit(baseline_one, item) for item in batch]
                for future in as_completed(futures):
                    found, ok = future.result()
                    if not ok:
                        stl_available = False
                    spikes.extend(found)
                    done += 1
                    if done % 200 == 0 or done == len(articles):
                        print(f"baselines {done}/{len(articles)}", flush=True)
    except PermissionError:
        print("scoring baselines in this process", flush=True)
        for index, item in enumerate(articles, start=1):
            found, ok = baseline_one(item)
            if not ok:
                stl_available = False
            spikes.extend(found)
            if index % 200 == 0 or index == len(articles):
                print(f"baselines {index}/{len(articles)}", flush=True)
    if not stl_available:
        print("statsmodels is not installed; STL baseline skipped")
    spikes.extend(isolation_forest_spikes(series, fit_articles))
    return spikes


def main():
    parser = argparse.ArgumentParser(description="Run the three proposal baselines.")
    parser.add_argument("--pageviews")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", type=Path, help="Article split CSV; fit Isolation Forest on non-test articles only.")
    args = parser.parse_args()
    if args.split and not args.output:
        parser.error("--split requires a new --output path")
    fit_articles = None
    if args.split:
        import csv
        with args.split.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        fit_articles = {r["article"] for r in rows if r["split"] in ("train", "validation", "val")}
        if not fit_articles:
            parser.error("No training articles in split file")
    path = find_pageviews(args.pageviews)
    if "v2" in Path(path).name and not args.split:
        parser.error("v2 pageviews need --split so Isolation Forest is fit without test articles. Use src/person2_v2.py for the final table.")
    series = load_pageviews(path)
    print(f"read {path}")
    if args.split:
        missing = set(series) - {r["article"] for r in rows}
        if missing:
            parser.error(f"Split file lacks {len(missing)} observed articles")
    spikes = library_spikes(series, fit_articles)
    out = args.output or SPIKES_PATH.with_name(BASELINE_PATH_NAME)
    write_spikes(out, spikes)
    counts = {}
    for spike in spikes:
        counts[spike["method"]] = counts.get(spike["method"], 0) + 1
    print(f"baseline spikes: {counts}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
