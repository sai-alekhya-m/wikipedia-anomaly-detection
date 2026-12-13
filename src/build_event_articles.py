#!/usr/bin/env python3
"""Build the event-page article list and its positive dates.

Reads data/processed/event_article_links.csv and keeps every specific
Current Events page from 2023–2025. A page is specific when its title
contains a year, its portal dates fall within 540 days, or it has fewer
than 8 distinct dates. Pages linked across the whole window, such as
United States or Gaza war, are left out.

Writes:

- data/raw/articles_v2.csv
- data/processed/event_page_labels.csv

One label row is kept per article and date. A context link is preferred
over a direct link. When several context rows share that date, the longest
portal sentence is kept: the shorter ones are usually headers for other
articles. If that sentence is only the article title, the longest sentence
from any link on that article-date is kept instead.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from labels import (
    BROAD_MIN_DATES,
    PAGEVIEW_END,
    PAGEVIEW_START,
    SHORT_SPAN_DAYS,
    YEAR_IN_TITLE,
    parse_day,
)

ROOT = Path(__file__).resolve().parent.parent
LINKS = ROOT / "data" / "processed" / "event_article_links.csv"
EVENTS = ROOT / "data" / "processed" / "current_events.csv"
ORIGINAL = ROOT / "data" / "raw" / "articles.csv"
ARTICLES_V2 = ROOT / "data" / "raw" / "articles_v2.csv"
LABELS_V2 = ROOT / "data" / "processed" / "event_page_labels.csv"

ARTICLE_FIELDS = ["article", "cohort", "category", "source"]
LABEL_FIELDS = [
    "date",
    "article",
    "category",
    "role",
    "use_in_main_score",
    "link_role",
    "section",
    "text",
]


def normalize(value):
    return " ".join(value.replace("_", " ").split()).casefold()


def text_is_only_title(text, article):
    stripped = (text or "").strip()
    if not stripped:
        return True
    return normalize(stripped) == normalize(article)


def load_portal_items():
    items = {}
    with EVENTS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            items[(row["date"][:10], row["item_index"])] = row
    return items


def load_original_articles():
    rows = []
    with ORIGINAL.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            article = (row.get("article") or "").strip()
            if article:
                rows.append((article, (row.get("category") or "").strip()))
    return rows


def in_window(row):
    article = (row.get("article") or "").strip()
    day = (row.get("date") or "")[:10]
    if not article or len(day) < 10:
        return False
    return PAGEVIEW_START.isoformat() <= day <= PAGEVIEW_END.isoformat()


def is_specific(article, dates):
    """Same specific/broad split as labels.article_roles."""
    ordered = sorted(dates)
    span = (ordered[-1] - ordered[0]).days
    if YEAR_IN_TITLE.search(article):
        return True
    if span <= SHORT_SPAN_DAYS:
        return True
    return len(ordered) < BROAD_MIN_DATES


def choose_label_source(article, rows):
    """Pick the portal row that should label this article-date."""
    def usable(row):
        return not text_is_only_title(row["text"], article)

    def rank(row):
        index = row["item_index"]
        index_value = int(index) if str(index).isdigit() else 10**9
        return (-len((row["text"] or "").strip()), index_value)

    context = [row for row in rows if row["link_role"] == "context"]
    pool = context or rows
    usable_pool = [row for row in pool if usable(row)]
    if not usable_pool:
        usable_pool = [row for row in rows if usable(row)] or pool
    return min(usable_pool, key=rank)


def most_common_section(dated_sections):
    counts = Counter()
    first_date = {}
    for day, section in dated_sections:
        section = (section or "").strip()
        if not section:
            continue
        counts[section] += 1
        first_date.setdefault(section, day)
    if not counts:
        return "event"
    return min(counts, key=lambda section: (-counts[section], first_date[section], section))


def grouped_links(portal):
    """Return specific article-date rows, plus how many broad titles were dropped."""
    grouped = defaultdict(list)
    dates = defaultdict(set)
    resolved = defaultdict(set)
    with LINKS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not in_window(row):
                continue
            article = row["article"].strip()
            day = row["date"][:10]
            dates[article].add(parse_day(day))
            resolved[article].add(row.get("resolved") or "")
            item = portal.get((day, row["item_index"]))
            grouped[(article, day)].append({
                "item_index": row["item_index"],
                "link_role": row["link_role"],
                "section": (item or {}).get("section", "") or "",
                "text": (item or {}).get("text", "") or "",
            })
    specific = {article for article, article_dates in dates.items() if is_specific(article, article_dates)}
    kept = {key: rows for key, rows in grouped.items() if key[0] in specific}
    unresolved = sum(1 for article in specific if resolved[article] == {"0"})
    return kept, len(dates) - len(specific), unresolved


def label_rows(grouped):
    chosen = []
    for (article, day) in sorted(grouped):
        source = choose_label_source(article, grouped[(article, day)])
        chosen.append({
            "date": day,
            "article": article,
            "link_role": source["link_role"],
            "section": (source["section"] or "").strip(),
            "text": source["text"] or "",
        })
    return chosen


def article_rows(original, labels):
    sections = defaultdict(list)
    for row in labels:
        sections[row["article"]].append((row["date"], row["section"]))
    event_category = {
        article: most_common_section(pairs) for article, pairs in sections.items()
    }
    original_titles = []
    original_category = {}
    for article, category in original:
        if article in original_category:
            continue
        original_titles.append(article)
        original_category[article] = category

    articles = []
    overlap = []
    for article in original_titles:
        if article in event_category:
            overlap.append(article)
            articles.append({
                "article": article,
                "cohort": "event",
                "category": event_category[article],
                "source": "current_events",
            })
        else:
            articles.append({
                "article": article,
                "cohort": "control",
                "category": original_category[article],
                "source": "original_sample",
            })
    original_set = set(original_titles)
    for article in sorted(event_category):
        if article in original_set:
            continue
        articles.append({
            "article": article,
            "cohort": "event",
            "category": event_category[article],
            "source": "current_events",
        })
    return articles, overlap, event_category


def apply_label_categories(labels, event_category):
    for row in labels:
        row["category"] = event_category[row["article"]]
        row["role"] = "specific"
        row["use_in_main_score"] = 1


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def check_mangaf(labels):
    rows = [row for row in labels if row["article"] == "2024 Mangaf building fire"]
    if len(rows) != 1:
        raise SystemExit(f"Expected one Mangaf label row, found {len(rows)}.")
    row = rows[0]
    if row["date"] != "2024-06-12":
        raise SystemExit(f"Mangaf label date is {row['date']}, expected 2024-06-12.")
    if row["link_role"] != "context":
        raise SystemExit(f"Mangaf link_role is {row['link_role']}, expected context.")
    if text_is_only_title(row["text"], row["article"]):
        raise SystemExit("Mangaf label text is only the article title.")
    if row["section"] != "Disasters and accidents":
        raise SystemExit(f"Mangaf section is {row['section']!r}.")


def main():
    original = load_original_articles()
    grouped, broad_left_out, unresolved_kept = grouped_links(load_portal_items())
    labels = label_rows(grouped)
    articles, overlap, event_category = article_rows(original, labels)
    apply_label_categories(labels, event_category)
    check_mangaf(labels)

    write_csv(ARTICLES_V2, articles, ARTICLE_FIELDS)
    write_csv(LABELS_V2, labels, LABEL_FIELDS)

    control = sum(1 for row in articles if row["cohort"] == "control")
    event = sum(1 for row in articles if row["cohort"] == "event")
    dates = {row["date"] for row in labels}
    print(f"control articles: {control}")
    print(f"event articles: {event}")
    print(f"event articles already in the original 2000: {len(overlap)}")
    print(f"label rows: {len(labels)}")
    print(f"distinct label dates: {len(dates)}")
    print(f"new event articles: {event - len(overlap)}")
    print(f"broad articles left out: {broad_left_out}")
    print(f"unresolved titles kept: {unresolved_kept}")
    print(f"wrote {ARTICLES_V2.relative_to(ROOT)}")
    print(f"wrote {LABELS_V2.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
