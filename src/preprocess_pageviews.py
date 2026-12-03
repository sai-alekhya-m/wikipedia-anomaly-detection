#!/usr/bin/env python3
"""Validate the downloaded page views and write a gzip CSV.

Missing articles stay in data/raw/pageviews_missing.csv. They are not filled
with zeros. Short holes inside an article are left as holes; the detector
fills gaps of at most three days later, and only for scoring.
"""

from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime, timedelta
from pathlib import Path

from labels import PAGEVIEW_END, PAGEVIEW_START

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "data" / "raw" / "articles.csv"
JSONL = ROOT / "data" / "raw" / "pageviews.jsonl"
MISSING = ROOT / "data" / "raw" / "pageviews_missing.csv"
CLEAN = ROOT / "data" / "processed" / "pageviews_clean.csv.gz"
GAPS = ROOT / "data" / "processed" / "pageviews_gap_summary.csv"
INVALID = ROOT / "data" / "processed" / "pageviews_invalid.csv"
SUMMARY = ROOT / "data" / "processed" / "pageviews_preprocessing_summary.json"


def parse_day(value):
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


def read_titles():
    with ARTICLES.open(newline="", encoding="utf-8") as handle:
        return [row["article"].strip() for row in csv.DictReader(handle) if row["article"].strip()]


def load_records():
    latest = {}
    if not JSONL.is_file():
        raise SystemExit(f"No download file at {JSONL}. Run src/collect_pageviews.py first.")
    with JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            article = record.get("article")
            if article:
                latest[article] = record
    return latest


def clean_points(article, points, invalid):
    kept = {}
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            invalid.append({"article": article, "date": "", "views": "", "reason": "malformed point"})
            continue
        raw_day, raw_views = item[0], item[1]
        try:
            day = parse_day(str(raw_day))
        except ValueError:
            invalid.append({"article": article, "date": raw_day, "views": raw_views, "reason": "bad date"})
            continue
        try:
            views = float(raw_views)
        except (TypeError, ValueError):
            invalid.append({"article": article, "date": day.isoformat(), "views": raw_views, "reason": "bad views"})
            continue
        if views < 0 or views != views:
            invalid.append({"article": article, "date": day.isoformat(), "views": raw_views, "reason": "negative or nan"})
            continue
        if day < PAGEVIEW_START or day > PAGEVIEW_END:
            invalid.append({"article": article, "date": day.isoformat(), "views": views, "reason": "outside window"})
            continue
        if day in kept:
            invalid.append({"article": article, "date": day.isoformat(), "views": views, "reason": "duplicate article-day"})
            continue
        kept[day] = int(views) if views.is_integer() else views
    return kept


def gap_row(article, kept):
    missing_days = 0
    gap_runs = 0
    max_gap = 0
    in_gap = False
    current = 0
    day = PAGEVIEW_START
    while day <= PAGEVIEW_END:
        if day in kept:
            if in_gap:
                gap_runs += 1
                max_gap = max(max_gap, current)
                in_gap = False
                current = 0
        else:
            missing_days += 1
            in_gap = True
            current += 1
        day += timedelta(days=1)
    if in_gap:
        gap_runs += 1
        max_gap = max(max_gap, current)
    return {
        "article": article,
        "observed_days": len(kept),
        "missing_days": missing_days,
        "gap_runs": gap_runs,
        "max_gap_days": max_gap,
    }


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    titles = read_titles()
    records = load_records()
    invalid = []
    gaps = []
    missing = []
    errors = []
    rows_written = 0
    duplicate_rows = 0
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    temporary = CLEAN.with_name(CLEAN.name + ".partial")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["article", "date", "views"])
        for article in titles:
            record = records.get(article)
            if record is None:
                errors.append(article)
                continue
            if record.get("status") == "missing":
                missing.append({
                    "article": article,
                    "http_status": record.get("http_status") or 404,
                })
                continue
            if record.get("status") != "ok":
                errors.append(article)
                continue
            kept = clean_points(article, record.get("points") or [], invalid)
            duplicate_rows += sum(1 for row in invalid if row["article"] == article and row["reason"] == "duplicate article-day")
            for day in sorted(kept):
                writer.writerow([article, day.isoformat(), kept[day]])
                rows_written += 1
            gaps.append(gap_row(article, kept))

    if errors:
        temporary.unlink(missing_ok=True)
        print(f"{len(errors)} articles have no finished download. Re-run src/collect_pageviews.py.")
        raise SystemExit(1)
    temporary.replace(CLEAN)

    write_csv(MISSING, missing, ["article", "http_status"])
    write_csv(GAPS, gaps, ["article", "observed_days", "missing_days", "gap_runs", "max_gap_days"])
    write_csv(INVALID, invalid, ["article", "date", "views", "reason"])
    articles_with_gaps = sum(1 for row in gaps if row["missing_days"])
    summary = {
        "window": [PAGEVIEW_START.isoformat(), PAGEVIEW_END.isoformat()],
        "articles_requested": len(titles),
        "articles_collected": sum(1 for row in gaps if row["observed_days"]),
        "articles_missing": len(missing),
        "articles_without_a_finished_download": len(errors),
        "rows": rows_written,
        "invalid_rows": len(invalid),
        "duplicate_rows": duplicate_rows,
        "articles_with_gaps": articles_with_gaps,
        "missing_days": sum(row["missing_days"] for row in gaps),
        "max_gap_days": max((row["max_gap_days"] for row in gaps), default=0),
        "output": str(CLEAN.relative_to(ROOT)),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
