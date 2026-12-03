#!/usr/bin/env python3
"""Separate specific events from broad topic pages.

The Current Events portal often links a general article, such as Earthquake,
on many unrelated days. Counting every one of those days as a positive makes
precision and recall measure the portal's linking habit, not a page-view spike.

A study article is specific when its title names a year, or when its portal
mentions fall inside a short stretch of days. Everything else with repeated
mentions across years is a broad topic. Broad topics still produce candidate
days, but only inside a burst of mentions, and those days are kept out of the
main score until someone checks them.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "data" / "raw" / "articles.csv"
STUDY_EVENTS = ROOT / "data" / "processed" / "study_article_events.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

PAGEVIEW_START = date(2023, 1, 1)
PAGEVIEW_END = date(2025, 12, 31)
SHORT_SPAN_DAYS = 540
BROAD_MIN_DATES = 8
BURST_WINDOW_DAYS = 7
BURST_MIN_DATES = 3
YEAR_IN_TITLE = re.compile(r"(?:19|20)\d{2}")


def parse_day(value):
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


def article_roles(events):
    """Return one row per study article that the portal actually mentions."""
    by_article = defaultdict(list)
    for row in events:
        by_article[(row["study_article"], row["study_category"])].append(row)

    roles = []
    for (article, category), rows in sorted(by_article.items()):
        days = sorted({parse_day(row["date"]) for row in rows})
        span = (days[-1] - days[0]).days
        named_year = YEAR_IN_TITLE.search(article) is not None
        if named_year or span <= SHORT_SPAN_DAYS:
            role = "specific"
        elif len(days) >= BROAD_MIN_DATES:
            role = "broad"
        else:
            role = "specific"
        roles.append({
            "article": article,
            "category": category,
            "role": role,
            "mentions": len(rows),
            "distinct_dates": len(days),
            "first_date": days[0].isoformat(),
            "last_date": days[-1].isoformat(),
            "span_days": span,
            "named_year": int(named_year),
        })
    return roles


def burst_dates(days):
    """Dates that sit in a tight cluster of portal mentions."""
    chosen = set()
    for day in days:
        nearby = [other for other in days if abs((other - day).days) <= BURST_WINDOW_DAYS]
        if len(nearby) >= BURST_MIN_DATES:
            chosen.update(nearby)
    return chosen


def candidate_rows(events, roles):
    role_of = {(row["article"], row["category"]): row["role"] for row in roles}
    grouped = defaultdict(list)
    for row in events:
        day = parse_day(row["date"])
        if not (PAGEVIEW_START <= day <= PAGEVIEW_END):
            continue
        grouped[(row["study_article"], row["study_category"])].append(row)

    candidates = []
    for (article, category), rows in grouped.items():
        role = role_of[(article, category)]
        days = sorted({parse_day(row["date"]) for row in rows})
        allowed = set(days) if role == "specific" else burst_dates(days)
        for row in rows:
            day = parse_day(row["date"])
            if day not in allowed:
                continue
            candidates.append({
                "date": day.isoformat(),
                "article": article,
                "category": category,
                "role": role,
                "use_in_main_score": int(role == "specific"),
                "link_role": row["link_role"],
                "section": row["section"],
                "text": row["text"],
                "source_page": row["source_page"],
            })
    candidates.sort(key=lambda row: (row["date"], row["category"], row["article"]))
    return candidates


def hand_review_sample(candidates):
    """A blank sheet for the manual check the proposal counts for half a point.

    The verified column is left empty on purpose. Filling it is the label work.
    """
    pools = defaultdict(list)
    for row in candidates:
        if row["link_role"] != "direct":
            continue
        pools[(row["category"], row["role"])].append(row)

    rng = random.Random(42)
    chosen = []
    for key in sorted(pools):
        rows = pools[key]
        rng.shuffle(rows)
        chosen.extend(rows[:5])
    chosen.sort(key=lambda row: (row["category"], row["role"], row["date"], row["article"]))
    sheet = []
    for row in chosen:
        copied = dict(row)
        copied["verified"] = ""
        copied["notes"] = ""
        sheet.append(copied)
    return sheet


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(roles, candidates):
    def count(rows, **wanted):
        return sum(1 for row in rows if all(row[key] == value for key, value in wanted.items()))

    categories = sorted({row["category"] for row in roles})
    by_category = {}
    for category in categories:
        by_category[category] = {
            "specific_articles": count(roles, category=category, role="specific"),
            "broad_articles": count(roles, category=category, role="broad"),
            "specific_candidate_rows": count(candidates, category=category, role="specific"),
            "broad_burst_rows": count(candidates, category=category, role="broad"),
        }
    return {
        "pageview_window": [PAGEVIEW_START.isoformat(), PAGEVIEW_END.isoformat()],
        "rule": {
            "specific": "title contains a year, or all portal mentions fall within 540 days",
            "broad": "mentions span more than 540 days, there are at least 8 distinct dates, and the title has no year",
            "main_score_uses": "specific articles only",
            "broad_bursts": "3 or more distinct mention dates inside a 15-day window; held out of the main score",
        },
        "study_articles_with_any_portal_mention": len(roles),
        "specific_articles": count(roles, role="specific"),
        "broad_articles": count(roles, role="broad"),
        "candidate_rows_in_pageview_window": len(candidates),
        "main_score_rows": count(candidates, use_in_main_score=1),
        "by_category": by_category,
    }


def main():
    with ARTICLES.open(newline="", encoding="utf-8") as handle:
        articles = list(csv.DictReader(handle))
    with STUDY_EVENTS.open(newline="", encoding="utf-8") as handle:
        events = list(csv.DictReader(handle))

    roles = article_roles(events)
    candidates = candidate_rows(events, roles)
    sample = hand_review_sample(candidates)
    summary = summarize(roles, candidates)
    summary["study_articles"] = len(articles)
    summary["study_articles_never_linked"] = len(articles) - len(roles)
    summary["hand_review_rows"] = len(sample)

    write_csv(PROCESSED / "article_roles.csv", roles)
    write_csv(PROCESSED / "label_candidates.csv", candidates)
    write_csv(RESULTS / "hand_review_sample.csv", sample)
    (RESULTS / "label_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"study articles: {len(articles)}")
    print(f"linked at least once: {len(roles)}  specific: {summary['specific_articles']}  broad: {summary['broad_articles']}")
    print(f"candidate rows in 2023-2025: {len(candidates)}  used in the main score: {summary['main_score_rows']}")
    print(f"hand-review sheet: {RESULTS / 'hand_review_sample.csv'} ({len(sample)} rows, verified column left blank)")
    for category, item in summary["by_category"].items():
        print(f"  {category}: {item}")


if __name__ == "__main__":
    main()
