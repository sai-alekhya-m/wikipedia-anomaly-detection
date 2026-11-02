#!/usr/bin/env python3
"""Preprocess the Wikipedia Current Events dataset.

The raw file has one row per portal bullet. This step prepares that file
for spike matching:

- Canonicalize section headings (the portal uses many spellings).
- Resolve article links through Wikipedia redirects so each title is the
  page that pageview queries should use.
- Map every event to those articles. A link on the bullet is "direct".
  A link on a parent bullet is "context", which lets a specific item
  explain a spike on the broader topic page.
- Flag topic-header bullets whose text is only a list of article titles.
- Record which resolved articles are in the 2,000-article study set.

Outputs in ``data/processed/``:

- current_events.csv: one cleaned row per bullet
- event_article_links.csv: one row per event-article pair
- study_article_events.csv: those pairs that hit the study set, with text
- current_events_preprocess_summary.json
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = (
    "CSE881-wikipedia-anomaly-detection/1.0 "
    "(https://github.com/sai-alekhya-m/wikipedia-anomaly-detection; "
    "shaaban1@msu.edu)"
)
ROOT = Path(__file__).resolve().parent.parent
RAW_EVENTS = ROOT / "data" / "raw" / "current_events.csv"
RAW_ARTICLES = ROOT / "data" / "raw" / "articles.csv"
PROCESSED = ROOT / "data" / "processed"
CLEAN_EVENTS = PROCESSED / "current_events.csv"
LINK_TABLE = PROCESSED / "event_article_links.csv"
STUDY_EVENTS = PROCESSED / "study_article_events.csv"
SUMMARY_PATH = PROCESSED / "current_events_preprocess_summary.json"
CACHE_PATH = PROCESSED / ".title_resolution_cache.json"

EVENT_FIELDS = [
    "date",
    "item_index",
    "section",
    "section_raw",
    "depth",
    "is_topic_header",
    "text",
    "linked_articles",
    "context_articles",
    "study_articles",
    "source_urls",
    "source_page",
]
LINK_FIELDS = [
    "date",
    "item_index",
    "article",
    "link_role",
    "resolved",
    "in_study_set",
    "study_article",
    "study_category",
]
STUDY_FIELDS = [
    "date",
    "article",
    "study_article",
    "study_category",
    "link_role",
    "section",
    "is_topic_header",
    "item_index",
    "text",
    "source_page",
]

CANONICAL_SECTIONS = [
    "Armed conflicts and attacks",
    "Arts and culture",
    "Business and economy",
    "Disasters and accidents",
    "Health and environment",
    "International relations",
    "Law and crime",
    "Politics and elections",
    "Science and technology",
    "Sports",
    "Holidays not aligned to the Gregorian Calendar",
    "Transportation",
    "Religion",
    "Royalty",
    "Society",
    "Other",
    "Uncategorized",
]

# Spellings that are not just capitalization or a trailing colon.
SECTION_ALIASES = {
    "sport": "Sports",
    "sporting events": "Sports",
    "wrestling news": "Sports",
    "business and economics": "Business and economy",
    "businesses and economy": "Business and economy",
    "business": "Business and economy",
    "business and finance": "Business and economy",
    "business and econony": "Business and economy",
    "armed conflict and attacks": "Armed conflicts and attacks",
    "armed attacks and conflicts": "Armed conflicts and attacks",
    "armed conflict and attack": "Armed conflicts and attacks",
    "armed conflicts": "Armed conflicts and attacks",
    "attacks and armed conflicts": "Armed conflicts and attacks",
    "armed conflicts and attack": "Armed conflicts and attacks",
    "disasters and incidents": "Disasters and accidents",
    "disaster and accidents": "Disasters and accidents",
    "disasters": "Disasters and accidents",
    "disasters and accident": "Disasters and accidents",
    "disssters and accidents": "Disasters and accidents",
    "natural disasters": "Disasters and accidents",
    "health": "Health and environment",
    "health and medicine": "Health and environment",
    "environment": "Health and environment",
    "politics and election": "Politics and elections",
    "politics": "Politics and elections",
    "politics and economics": "Politics and elections",
    "religion and politics": "Politics and elections",
    "science": "Science and technology",
    "science and nature": "Science and technology",
    "science and environment": "Science and technology",
    "science & technology": "Science and technology",
    "science and research": "Science and technology",
    "art and culture": "Arts and culture",
    "art & literature": "Arts and culture",
    "arts and cultures": "Arts and culture",
    "culture and media": "Arts and culture",
    "music": "Arts and culture",
    "media": "Arts and culture",
    "video games": "Arts and culture",
    "law and crimes": "Law and crime",
    "law and order": "Law and crime",
    "crime": "Law and crime",
    "crime and law": "Law and crime",
    "international relation": "International relations",
    "transport": "Transportation",
    "(none)": "Uncategorized",
    "": "Uncategorized",
}


def section_map() -> dict[str, str]:
    mapping = {name.casefold(): name for name in CANONICAL_SECTIONS}
    mapping.update(SECTION_ALIASES)
    return mapping


SECTION_MAP = section_map()


def canonicalize_section(raw: str) -> str:
    text = re.sub(r"\s+", " ", (raw or "").strip()).strip(" :;")
    key = text.casefold()
    if key not in SECTION_MAP:
        raise KeyError(raw)
    return SECTION_MAP[key]


def clean_title(title: str) -> str:
    title = html.unescape(title).replace("_", " ")
    return re.sub(r"\s+", " ", title).strip()


def title_key(title: str) -> str:
    return clean_title(title).casefold()


def split_titles(value: str) -> list[str]:
    titles: list[str] = []
    seen: set[str] = set()
    for part in (value or "").split("|"):
        title = clean_title(part)
        if title and title not in seen:
            seen.add(title)
            titles.append(title)
    return titles


def is_topic_header(text: str, links: list[str]) -> bool:
    """True when the bullet is only a list of article titles, not a sentence."""
    if not text or not links:
        return False
    cleaned = text.strip(" ,;:")
    keys = {title_key(title) for title in links}
    if title_key(cleaned) in keys:
        return True
    if len(links) == 1 and ". " not in cleaned and len(cleaned.split()) <= 6:
        if title_key(cleaned) in title_key(links[0]) or title_key(links[0]) in title_key(cleaned):
            return True
    parts = [
        part.strip(" ,;:")
        for part in re.split(r"\s*[,;]\s*|\s*:\s*", cleaned)
        if part.strip(" ,;:")
    ]
    return bool(parts) and all(title_key(part) in keys for part in parts)


def canonical_from_payload(requested: list[str], payload: dict) -> dict[str, str | None]:
    """Map each requested title to its canonical page, or None if missing."""
    query = payload.get("query", {})
    normalized = {
        item["from"]: item["to"] for item in query.get("normalized", [])
    }
    redirects = {
        item["from"]: item["to"] for item in query.get("redirects", [])
    }
    pages = {page["title"]: page for page in query.get("pages", [])}
    resolved: dict[str, str | None] = {}
    for original in requested:
        current = normalized.get(original, original)
        seen: set[str] = set()
        while current in redirects and current not in seen:
            seen.add(current)
            current = redirects[current]
        page = pages.get(current)
        if not page or page.get("missing") or page.get("invalid"):
            resolved[original] = None
        else:
            resolved[original] = page["title"]
    return resolved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean Current Events rows and map them to articles."
    )
    parser.add_argument("--events", type=Path, default=RAW_EVENTS)
    parser.add_argument("--articles", type=Path, default=RAW_ARTICLES)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument(
        "--user-agent",
        default=os.environ.get("WIKIMEDIA_USER_AGENT", DEFAULT_USER_AGENT),
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def api_post(params: dict[str, str], user_agent: str) -> dict:
    body = urllib.parse.urlencode(params).encode()
    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code not in {429, 502, 503, 504}:
                detail = error.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(
                    f"Wikipedia API HTTP {error.code}: {detail}"
                ) from error
            wait = _retry_wait(error.headers.get("Retry-After"), attempt)
            print(f"HTTP {error.code}. Waiting {wait:.0f}s...", flush=True)
            time.sleep(wait)
            continue
        except urllib.error.URLError as error:
            last_error = error
            wait = _retry_wait(None, attempt)
            print(f"Network error ({error}). Waiting {wait:.0f}s...", flush=True)
            time.sleep(wait)
            continue

        error_info = payload.get("error")
        if error_info:
            code = error_info.get("code", "")
            if code in {"maxlag", "ratelimited", "readonly"}:
                last_error = RuntimeError(str(error_info))
                wait = _retry_wait(None, attempt)
                print(f"API {code}. Waiting {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Wikipedia API error: {error_info}")
        return payload
    raise RuntimeError(f"Wikipedia API failed after retries: {last_error}")


def _retry_wait(retry_after: str | None, attempt: int) -> float:
    try:
        return max(5.0, float(retry_after))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float(10 * (attempt + 1))


def resolve_batch(titles: list[str], user_agent: str) -> dict[str, str | None]:
    payload = api_post(
        {
            "action": "query",
            "titles": "|".join(titles),
            "redirects": "1",
            "format": "json",
            "formatversion": "2",
            "maxlag": "5",
        },
        user_agent,
    )
    return canonical_from_payload(titles, payload)


def resolve_titles(
    titles: list[str],
    user_agent: str,
    batch_size: int,
    delay: float,
) -> dict[str, str | None]:
    if batch_size < 1 or batch_size > 50:
        raise ValueError("--batch-size must be between 1 and 50")
    cache: dict[str, str | None] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"Loaded {len(cache)} cached title resolutions", flush=True)

    pending = [title for title in titles if title not in cache]
    print(f"Resolving {len(pending)} article titles...", flush=True)

    def resolve_group(group: list[str]) -> None:
        if not group:
            return
        try:
            cache.update(resolve_batch(group, user_agent))
            return
        except RuntimeError as error:
            if len(group) == 1:
                print(f"Could not resolve {group[0]!r}: {error}", flush=True)
                cache[group[0]] = None
                return
            midpoint = len(group) // 2
            resolve_group(group[:midpoint])
            resolve_group(group[midpoint:])

    for offset in range(0, len(pending), batch_size):
        resolve_group(pending[offset : offset + batch_size])
        done = min(offset + batch_size, len(pending))
        if done == len(pending) or done % (batch_size * 10) == 0:
            CACHE_PATH.write_text(
                json.dumps(cache, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"Resolved {done}/{len(pending)} titles...", flush=True)
        if done < len(pending) and delay > 0:
            time.sleep(delay)

    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return {title: cache.get(title) for title in titles}


def load_events(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_study(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def resolve_link_list(
    titles: list[str],
    resolution: dict[str, str | None],
) -> list[tuple[str, str | None]]:
    """Return (output title, canonical or None) with duplicates collapsed."""
    chosen: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for title in titles:
        canonical = resolution.get(title)
        output = canonical or title
        key = title_key(output)
        if key in seen:
            continue
        seen.add(key)
        chosen.append((output, canonical))
    return chosen


def preprocess(
    events: list[dict[str, str]],
    study_rows: list[dict[str, str]],
    resolution: dict[str, str | None],
) -> dict:
    study_by_canonical: dict[str, dict[str, str]] = {}
    study_collisions = 0
    for row in study_rows:
        original = clean_title(row["article"])
        canonical = resolution.get(original) or original
        if canonical in study_by_canonical:
            study_collisions += 1
            continue
        study_by_canonical[canonical] = {
            "study_article": original,
            "study_category": row["category"],
        }

    exact_overlap = 0
    study_originals = {clean_title(row["article"]) for row in study_rows}
    section_counts: Counter[str] = Counter()
    topic_headers = 0
    link_rows = 0
    direct_rows = 0
    context_rows = 0
    resolved_links = 0
    unresolved_links = 0
    study_event_rows = 0
    study_articles_hit: set[str] = set()
    study_mention_counts: Counter[str] = Counter()

    PROCESSED.mkdir(parents=True, exist_ok=True)
    with (
        CLEAN_EVENTS.open("w", newline="", encoding="utf-8") as event_file,
        LINK_TABLE.open("w", newline="", encoding="utf-8") as link_file,
        STUDY_EVENTS.open("w", newline="", encoding="utf-8") as study_file,
    ):
        event_writer = csv.DictWriter(event_file, fieldnames=EVENT_FIELDS)
        link_writer = csv.DictWriter(link_file, fieldnames=LINK_FIELDS)
        study_writer = csv.DictWriter(study_file, fieldnames=STUDY_FIELDS)
        event_writer.writeheader()
        link_writer.writeheader()
        study_writer.writeheader()

        for event in events:
            raw_links = split_titles(event["linked_articles"])
            raw_context = split_titles(event["context_articles"])
            if study_originals.intersection(raw_links) or study_originals.intersection(raw_context):
                exact_overlap += 1

            section = canonicalize_section(event["section"])
            section_counts[section] += 1
            header = is_topic_header(event["text"], raw_links)
            if header:
                topic_headers += 1

            direct = resolve_link_list(raw_links, resolution)
            direct_keys = {title_key(title) for title, _canonical in direct}
            context = [
                item
                for item in resolve_link_list(raw_context, resolution)
                if title_key(item[0]) not in direct_keys
            ]

            study_titles: list[str] = []
            for role, pairs in (("direct", direct), ("context", context)):
                for output, canonical in pairs:
                    info = study_by_canonical.get(canonical or "")
                    in_study = info is not None
                    if canonical:
                        resolved_links += 1
                    else:
                        unresolved_links += 1
                    if in_study and info is not None:
                        study_titles.append(info["study_article"])
                        study_articles_hit.add(info["study_article"])
                        study_mention_counts[info["study_article"]] += 1
                        study_event_rows += 1
                    link_rows += 1
                    if role == "direct":
                        direct_rows += 1
                    else:
                        context_rows += 1
                    link_writer.writerow(
                        {
                            "date": event["date"],
                            "item_index": event["item_index"],
                            "article": output,
                            "link_role": role,
                            "resolved": "1" if canonical else "0",
                            "in_study_set": "1" if in_study else "0",
                            "study_article": info["study_article"] if info else "",
                            "study_category": info["study_category"] if info else "",
                        }
                    )
                    if in_study and info is not None:
                        study_writer.writerow(
                            {
                                "date": event["date"],
                                "article": output,
                                "study_article": info["study_article"],
                                "study_category": info["study_category"],
                                "link_role": role,
                                "section": section,
                                "is_topic_header": "1" if header else "0",
                                "item_index": event["item_index"],
                                "text": event["text"],
                                "source_page": event["source_page"],
                            }
                        )

            event_writer.writerow(
                {
                    "date": event["date"],
                    "item_index": event["item_index"],
                    "section": section,
                    "section_raw": event["section"],
                    "depth": event["depth"],
                    "is_topic_header": "1" if header else "0",
                    "text": event["text"],
                    "linked_articles": "|".join(title for title, _ in direct),
                    "context_articles": "|".join(title for title, _ in context),
                    "study_articles": "|".join(dict.fromkeys(study_titles)),
                    "source_urls": event["source_urls"],
                    "source_page": event["source_page"],
                }
            )

    redirected = 0
    normalized_only = 0
    missing = 0
    unchanged = 0
    redirect_examples: list[dict[str, str]] = []
    for original, canonical in resolution.items():
        if not canonical:
            missing += 1
        elif canonical == original:
            unchanged += 1
        elif canonical.casefold() == original.casefold():
            normalized_only += 1
        else:
            redirected += 1
            if len(redirect_examples) < 15:
                redirect_examples.append({"from": original, "to": canonical})

    summary = {
        "source": "data/raw/current_events.csv",
        "input_rows": len(events),
        "output_rows": len(events),
        "topic_headers": topic_headers,
        "prose_items": len(events) - topic_headers,
        "canonical_sections": dict(section_counts.most_common()),
        "unique_titles_resolved": len(resolution),
        "titles_unchanged": unchanged,
        "titles_case_normalized": normalized_only,
        "titles_redirected": redirected,
        "titles_missing": missing,
        "redirect_examples": redirect_examples,
        "link_rows": link_rows,
        "direct_link_rows": direct_rows,
        "context_link_rows": context_rows,
        "resolved_link_mentions": resolved_links,
        "unresolved_link_mentions": unresolved_links,
        "study_articles": len(study_rows),
        "study_articles_with_events": len(study_articles_hit),
        "study_event_rows": study_event_rows,
        "events_touching_study_before_resolution": exact_overlap,
        "study_title_collisions": study_collisions,
        "top_study_articles": [
            {
                "article": article,
                "category": next(
                    row["category"]
                    for row in study_rows
                    if clean_title(row["article"]) == article
                ),
                "mentions": count,
            }
            for article, count in study_mention_counts.most_common(15)
        ],
        "outputs": [
            "data/processed/current_events.csv",
            "data/processed/event_article_links.csv",
            "data/processed/study_article_events.csv",
        ],
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    # The category counter above is articles, not mentions. Replace with mention counts.
    mention_categories: Counter[str] = Counter()
    for article, count in study_mention_counts.items():
        category = next(
            row["category"] for row in study_rows if clean_title(row["article"]) == article
        )
        mention_categories[category] += count
    summary["study_mentions_by_category"] = dict(mention_categories)
    summary["study_articles_by_category"] = dict(
        Counter(
            next(row["category"] for row in study_rows if clean_title(row["article"]) == article)
            for article in study_articles_hit
        )
    )
    return summary


def validate(summary: dict, events: list[dict[str, str]]) -> None:
    problems: list[str] = []
    if summary["output_rows"] != summary["input_rows"]:
        problems.append("cleaned row count does not match the raw file")
    if summary["topic_headers"] < 40000 or summary["topic_headers"] > 70000:
        problems.append(
            f"unexpected topic-header count: {summary['topic_headers']}"
        )
    if summary["titles_missing"] > summary["unique_titles_resolved"] * 0.05:
        problems.append(
            f"too many unresolved titles: {summary['titles_missing']}"
        )
    if not any(
        event["date"] == "2024-01-15" and "Houthi" in event["text"]
        for event in events
    ):
        problems.append("2024-01-15 Houthi item is missing")
    if summary["link_rows"] < summary["input_rows"]:
        problems.append("article map is smaller than the event file")
    if problems:
        raise RuntimeError(
            "Current Events preprocessing failed validation: "
            + "; ".join(problems)
        )


def write_summary(summary: dict) -> None:
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_self_test() -> None:
    if canonicalize_section("Sports:") != "Sports":
        raise AssertionError(canonicalize_section("Sports:"))
    if canonicalize_section("Disssters and accidents") != "Disasters and accidents":
        raise AssertionError("typo section")
    if canonicalize_section("sport") != "Sports":
        raise AssertionError("sport alias")
    if canonicalize_section("LAW AND CRIME") != "Law and crime":
        raise AssertionError("case fold")
    if canonicalize_section("") != "Uncategorized":
        raise AssertionError("empty section")

    if not is_topic_header(
        "Israeli–Palestinian conflict",
        ["Israeli–Palestinian conflict"],
    ):
        raise AssertionError("exact header")
    if not is_topic_header(
        "Sinai insurgency: July 2015 Sinai attacks",
        ["Sinai insurgency", "July 2015 Sinai attacks"],
    ):
        raise AssertionError("colon header")
    if is_topic_header(
        "Houthi militants launch a missile at the ship.",
        ["Houthi movement", "Gulf of Aden"],
    ):
        raise AssertionError("prose was marked as a header")
    if not is_topic_header("Houthi", ["Houthi movement"]):
        raise AssertionError("piped label header")

    payload = {
        "query": {
            "normalized": [{"from": "bank robbery", "to": "Bank robbery"}],
            "redirects": [{"from": "Houthis", "to": "Houthi movement"}],
            "pages": [
                {"title": "Bank robbery", "pageid": 1},
                {"title": "Houthi movement", "pageid": 2},
                {"title": "Missing page", "missing": True},
            ],
        }
    }
    resolved = canonical_from_payload(
        ["bank robbery", "Houthis", "Missing page"],
        payload,
    )
    if resolved != {
        "bank robbery": "Bank robbery",
        "Houthis": "Houthi movement",
        "Missing page": None,
    }:
        raise AssertionError(resolved)

    collapsed = resolve_link_list(
        ["Houthis", "Houthi movement"],
        {"Houthis": "Houthi movement", "Houthi movement": "Houthi movement"},
    )
    if collapsed != [("Houthi movement", "Houthi movement")]:
        raise AssertionError(collapsed)
    print("Preprocess self-test passed.")


def main(argv: list[str] | None = None) -> None:
    run_self_test()
    args = parse_args(argv)
    if args.self_test:
        return

    events = load_events(args.events)
    study_rows = load_study(args.articles)
    print(f"Loaded {len(events)} events and {len(study_rows)} study articles")
    for event in events:
        canonicalize_section(event["section"])

    titles = []
    seen_titles: set[str] = set()
    for event in events:
        for title in split_titles(event["linked_articles"]) + split_titles(
            event["context_articles"]
        ):
            if title not in seen_titles:
                seen_titles.add(title)
                titles.append(title)
    for row in study_rows:
        title = clean_title(row["article"])
        if title not in seen_titles:
            seen_titles.add(title)
            titles.append(title)

    resolution = resolve_titles(
        titles,
        user_agent=args.user_agent,
        batch_size=args.batch_size,
        delay=args.delay,
    )
    summary = preprocess(events, study_rows, resolution)
    validate(summary, events)
    write_summary(summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - top-level CLI report
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
