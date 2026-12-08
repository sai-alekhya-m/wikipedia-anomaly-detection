#!/usr/bin/env python3
"""Hand-review a sample of event-page labels against the view series.

A Current Events link says the portal mentioned the article. It does not
say the page's traffic was unusual. This script pulls a fixed sample and
records the views around each labeled day so that review can be checked.
"""

from __future__ import annotations

import csv
import gzip
import json
import random
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "data" / "processed" / "event_page_labels.csv"
PAGEVIEWS = ROOT / "data" / "processed" / "pageviews_v2.csv.gz"
OUTPUT = ROOT / "results" / "label_inspection.json"
SAMPLE_SIZE = 15


def parse_day(value):
    from datetime import datetime
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


def load_sample():
    with LABELS.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["use_in_main_score"] == "1"]
    rng = random.Random(881)
    rng.shuffle(rows)
    # One label per article so the sample is not fifteen days of one war.
    chosen = []
    seen = set()
    for row in rows:
        if row["article"] in seen:
            continue
        seen.add(row["article"])
        chosen.append(row)
        if len(chosen) == SAMPLE_SIZE:
            break
    return chosen


def load_series(articles):
    series = {article: [] for article in articles}
    with gzip.open(PAGEVIEWS, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            article = row["article"]
            if article not in series:
                continue
            series[article].append((parse_day(row["date"]), float(row["views"])))
    for points in series.values():
        points.sort()
    return series


def review_row(row, points):
    day = parse_day(row["date"])
    by_day = {item_day: views for item_day, views in points}
    prior = [views for item_day, views in points if item_day < day][-28:]
    window = [by_day[day + timedelta(days=offset)] for offset in range(-2, 3) if day + timedelta(days=offset) in by_day]
    peak = max(window) if window else None
    baseline = sorted(prior)[len(prior) // 2] if prior else None
    fold = None
    if peak is not None and baseline:
        fold = peak / baseline
    if not points:
        screen = "no_pageviews"
    elif len(prior) < 7:
        screen = "too_little_history_to_judge"
    elif fold is not None and fold >= 3 and peak >= 50:
        screen = "views_rose"
    else:
        screen = "no_clear_traffic_spike"
    return {
        "article": row["article"],
        "date": row["date"],
        "section": row["section"],
        "text": row["text"],
        "observed_days": len(points),
        "prior_days": len(prior),
        "prior_median_views": None if baseline is None else round(baseline, 1),
        "peak_views_within_2_days": None if peak is None else round(peak, 1),
        "peak_over_prior_median": None if fold is None else round(fold, 2),
        "screen": screen,
    }


def main():
    sample = load_sample()
    series = load_series({row["article"] for row in sample})
    reviewed = [review_row(row, series[row["article"]]) for row in sample]
    counts = {}
    for row in reviewed:
        counts[row["screen"]] = counts.get(row["screen"], 0) + 1
    report = {
        "label_meaning": (
            "These rows are event-associated labels: the Current Events portal linked the article "
            "on that date. They are not verified anomaly ground truth. A link can fall on a day "
            "when views did not spike."
        ),
        "sample_size": len(reviewed),
        "sample_rule": "15 articles, one labeled day each, shuffled with seed 881",
        "screen_rule": (
            "views_rose means the highest view count within 2 days is at least 3 times the median "
            "of up to 28 earlier observed days and at least 50 views. Anything else with enough "
            "history is no_clear_traffic_spike. This screen is a reading aid for the hand review, "
            "not a detector threshold."
        ),
        "screen_counts": counts,
        "examples": reviewed,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sample_size": len(reviewed), "screen_counts": counts, "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
