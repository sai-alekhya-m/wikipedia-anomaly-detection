#!/usr/bin/env python3
"""Collect Wikipedia Current Events into a dated event list.

The project proposal matches page-view spikes to real-world events.
Monthly portal archives (for example ``Portal:Current events/January 2024``)
do not store the items themselves; they transclude one page per day
(``Portal:Current events/2024 January 15``). This script downloads those
daily pages and writes one row per bullet.

Wikimedia pageview data begins on 2015-07-01, so the default range starts
there and runs through today. Pass ``--start`` and ``--end`` to override.

Output columns in ``data/raw/current_events.csv``:

- date: ISO date of the portal page
- item_index: reading order within that day, starting at 1
- section: heading such as "Armed conflicts and attacks" or "Sports"
- depth: bullet nesting level (1 is a top-level item)
- text: item text with wiki markup removed
- linked_articles: article titles linked from this bullet, separated by ``|``
- context_articles: article titles linked from ancestor bullets, separated by ``|``
- source_urls: external citation URLs, separated by ``|``
- source_page: daily portal page title

Set ``WIKIMEDIA_USER_AGENT`` to override the default contact string.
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
from datetime import date, datetime, timedelta
from pathlib import Path

API_URL = "https://en.wikipedia.org/w/api.php"
DEFAULT_USER_AGENT = (
    "CSE881-wikipedia-anomaly-detection/1.0 "
    "(https://github.com/sai-alekhya-m/wikipedia-anomaly-detection; "
    "shaaban1@msu.edu)"
)
PAGEVIEW_START = date(2015, 7, 1)
OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
    / "current_events.csv"
)
SUMMARY_FILE = OUTPUT_FILE.with_name("current_events_summary.json")

FIELDNAMES = [
    "date",
    "item_index",
    "section",
    "depth",
    "text",
    "linked_articles",
    "context_articles",
    "source_urls",
    "source_page",
]

# Prefixes before a colon that are namespaces or sister-project links,
# not article titles. Matching is case-insensitive.
SKIP_PREFIXES = {
    "category",
    "file",
    "image",
    "media",
    "special",
    "template",
    "help",
    "wikipedia",
    "wp",
    "project",
    "portal",
    "user",
    "module",
    "draft",
    "mediawiki",
    "timedtext",
    "book",
    "talk",
    "user talk",
    "wikipedia talk",
    "file talk",
    "image talk",
    "template talk",
    "help talk",
    "category talk",
    "portal talk",
    "draft talk",
    "module talk",
    "mediawiki talk",
    "commons",
    "wiktionary",
    "wikt",
    "wikisource",
    "wikidata",
    "wikinews",
    "wikibooks",
    "wikiquote",
    "wikiversity",
    "wikivoyage",
    "wikispecies",
    "meta",
    "metawiki",
    "foundation",
    "outreach",
    "incubator",
    "mw",
    "phabricator",
    "w",
    "q",
    "s",
    "b",
    "n",
    "v",
    "voy",
    "d",
    "c",
    "m",
}

START_MARK = re.compile(
    r"<!--\s*All news items below this(?:\s+line)?\s*-->",
    re.IGNORECASE,
)
END_MARK = re.compile(
    r"<!--\s*All news items above this(?:\s+line)?\s*-->",
    re.IGNORECASE,
)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
LINK_RE = re.compile(
    r"\[\[([^\[\]|#]+?)(#[^\[\]|]*)?(?:\|([^\[\]]*?))?\]\]"
)
EXT_RE = re.compile(
    r"\[(https?://[^\]\s]+)(?:\s+([^\]]*))?\]",
    re.IGNORECASE,
)
# Also consumes a comma that separates neighboring citations, as in
# "[url (AP)], [url (Reuters)]".
CITATION_RE = re.compile(
    r"\s*(?:,\s*)?\[https?://[^\]\s]+(?:\s+[^\]]*)?\]",
    re.IGNORECASE,
)
BARE_URL_RE = re.compile(r"https?://[^\s\]<>'\"]+")
TAG_RE = re.compile(r"<[^>]+>")
REF_RE = re.compile(r"<ref\b[^>]*>.*?</ref>", re.IGNORECASE | re.DOTALL)
SECTION_BOLD_RE = re.compile(r"^'''(.+?)'''\s*$")
SECTION_DEF_RE = re.compile(r"^;+(.+)$")
BULLET_RE = re.compile(r"^(\*+)\s*(.*)$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download Wikipedia Current Events daily pages and "
            "write a dated event list."
        )
    )
    parser.add_argument(
        "--start",
        default=PAGEVIEW_START.isoformat(),
        help="First date to collect, YYYY-MM-DD. Default: 2015-07-01.",
    )
    parser.add_argument(
        "--end",
        default=date.today().isoformat(),
        help="Last date to collect, YYYY-MM-DD. Default: today.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE,
        help=f"CSV output path. Default: {OUTPUT_FILE}",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Daily pages requested per API call (max 50).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.4,
        help="Seconds to wait after each successful API call.",
    )
    parser.add_argument(
        "--user-agent",
        default=os.environ.get("WIKIMEDIA_USER_AGENT", DEFAULT_USER_AGENT),
        help="HTTP User-Agent sent to the Wikimedia API.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run parser checks and exit.",
    )
    return parser.parse_args(argv)


def daterange(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def page_title(day: date) -> str:
    """Daily archive title, unpadded day, as used by Month Inclusion."""
    return f"Portal:Current events/{day.year} {day.strftime('%B')} {day.day}"


def _bullet_count(text: str) -> int:
    return sum(1 for line in text.splitlines() if line.strip().startswith("*"))


def extract_body(wikitext: str) -> str | None:
    """Return the news-item region of a daily page.

    Most pages wrap items in the two standard HTML comments. A few
    archives omit the closing comment, shorten it, or leave the opening
    comment at the bottom. Fall back to whichever side of the opening
    comment actually contains the bullets.
    """
    start = START_MARK.search(wikitext)
    end = END_MARK.search(wikitext)
    if start and end and end.start() > start.end():
        body = wikitext[start.end() : end.start()]
        if _bullet_count(body) > 0:
            return body
    if start:
        after = wikitext[start.end() :]
        before = wikitext[: start.start()]
        if _bullet_count(after) >= _bullet_count(before) and _bullet_count(after) > 0:
            return after
        if _bullet_count(before) > 0:
            return before
    if _bullet_count(wikitext) > 0:
        return wikitext
    return None


def strip_templates(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("{{", i):
            j = i + 2
            depth = 1
            while j < n and depth:
                if text.startswith("{{", j):
                    depth += 1
                    j += 2
                elif text.startswith("}}", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            if depth == 0:
                i = j
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def normalize_title(raw: str) -> str | None:
    title = html.unescape(raw).replace("_", " ").strip()
    title = re.sub(r"\s+", " ", title)
    if title.startswith(":"):
        title = title[1:].strip()
    if not title or title.startswith("#"):
        return None
    if ":" in title:
        prefix = title.split(":", 1)[0].strip().lower()
        if prefix in SKIP_PREFIXES or re.fullmatch(r"[a-z]{2,3}", prefix):
            return None
    return title


def unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def extract_links(text: str) -> list[str]:
    links: list[str] = []
    for match in LINK_RE.finditer(text):
        title = normalize_title(match.group(1))
        if title:
            links.append(title)
    return unique(links)


def extract_urls(text: str) -> list[str]:
    urls: list[str] = []
    for match in EXT_RE.finditer(text):
        urls.append(match.group(1).rstrip(".,);"))
    without_ext = EXT_RE.sub(" ", text)
    for match in BARE_URL_RE.finditer(without_ext):
        urls.append(match.group(0).rstrip(".,);"))
    return unique(urls)


def to_plain(text: str) -> str:
    text = REF_RE.sub(" ", text)
    text = re.sub(
        r"\[url\s*=\s*https?://[^\]\s]+(?:\s+[^\]]*)?\]?",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = CITATION_RE.sub(" ", text)
    text = re.sub(r"\[?https?://\S+", " ", text, flags=re.IGNORECASE)
    text = LINK_RE.sub(
        lambda match: (match.group(3) or match.group(1) or "").strip(),
        text,
    )
    text = strip_templates(text)
    text = TAG_RE.sub(" ", text)
    text = re.sub(r"'{2,}", "", text)
    text = text.replace("[[", "").replace("]]", "")
    text = html.unescape(text).replace("\xa0", " ")
    # Citation lists leave a space before the comma (" . , ").
    # Real sentence commas have no space before them.
    text = re.sub(r"\s+,", "", text)
    text = re.sub(r"\s+", " ", text).strip(" \t-–—")
    return text


def section_name(raw: str) -> str | None:
    bold = SECTION_BOLD_RE.match(raw)
    if bold:
        name = to_plain(bold.group(1))
        return name or None
    definition = SECTION_DEF_RE.match(raw)
    if definition:
        name = to_plain(definition.group(1))
        return name or None
    return None


def parse_events(wikitext: str, day: date, source: str) -> list[dict[str, str]]:
    """Parse one daily page into event rows.

    Returns an empty list when the news-item markers are absent.
    """
    body = extract_body(wikitext)
    if body is None:
        return []

    body = COMMENT_RE.sub("", body)
    rows: list[dict[str, str]] = []
    section = ""
    stack: list[tuple[int, list[str]]] = []
    pending: tuple[int, str] | None = None

    def flush() -> None:
        nonlocal pending
        if pending is None:
            return
        depth, content = pending
        pending = None
        links = extract_links(content)
        urls = extract_urls(content)
        text = to_plain(content)
        if not text and not links:
            return

        while stack and stack[-1][0] >= depth:
            stack.pop()
        context: list[str] = []
        for _ancestor_depth, ancestor_links in stack:
            context.extend(ancestor_links)
        context = [title for title in unique(context) if title not in links]

        rows.append(
            {
                "date": day.isoformat(),
                "item_index": str(len(rows) + 1),
                "section": section,
                "depth": str(depth),
                "text": text,
                "linked_articles": "|".join(links),
                "context_articles": "|".join(context),
                "source_urls": "|".join(urls),
                "source_page": source,
            }
        )
        stack.append((depth, links))

    for line in body.splitlines():
        raw = line.strip()
        if not raw or raw in {"}", "}}", "}}}", "{|", "|}", "----"}:
            continue
        if raw.startswith("|") or raw.startswith("{|"):
            continue
        if raw.startswith("{{") and raw.endswith("}}"):
            continue

        found_section = section_name(raw)
        if found_section:
            flush()
            section = found_section
            stack.clear()
            continue

        bullet = BULLET_RE.match(raw)
        if bullet:
            flush()
            pending = (len(bullet.group(1)), bullet.group(2).strip())
            continue

        if pending is not None and not raw.startswith("<div") and not raw.startswith("</"):
            depth, content = pending
            pending = (depth, f"{content} {raw}")

    flush()
    return rows


def api_get(params: dict[str, str], user_agent: str) -> dict:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{API_URL}?{query}",
        headers={"User-Agent": user_agent, "Accept": "application/json"},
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
                last_error = RuntimeError(error_info)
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


def fetch_wikitext(
    titles: list[str], user_agent: str
) -> dict[str, str | None]:
    """Return wikitext for each title. Missing pages map to None."""
    payload = api_get(
        {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "titles": "|".join(titles),
            "format": "json",
            "formatversion": "2",
            "redirects": "0",
            "maxlag": "5",
        },
        user_agent,
    )
    found: dict[str, str | None] = {title: None for title in titles}
    for page in payload.get("query", {}).get("pages", []):
        title = page.get("title")
        if title not in found:
            continue
        if page.get("missing") or page.get("invalid"):
            found[title] = None
            continue
        revisions = page.get("revisions") or []
        if not revisions:
            found[title] = None
            continue
        slot = revisions[0].get("slots", {}).get("main", {})
        found[title] = slot.get("content") or revisions[0].get("content")
    return found


def collect(
    start: date,
    end: date,
    output: Path,
    batch_size: int,
    delay: float,
    user_agent: str,
) -> dict:
    if batch_size < 1 or batch_size > 50:
        raise ValueError("--batch-size must be between 1 and 50")
    if end < start:
        raise ValueError("--end is before --start")

    days = list(daterange(start, end))
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(output) + ".partial")

    stats: dict = {
        "source": "https://en.wikipedia.org/wiki/Portal:Current_events",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "days_requested": len(days),
        "days_found": 0,
        "days_missing": 0,
        "days_without_markers": 0,
        "rows": 0,
        "rows_with_links": 0,
        "unique_linked_articles": 0,
        "missing_dates": [],
        "pages_without_markers": [],
        "sections": {},
        "output": str(output),
    }
    section_counts: Counter[str] = Counter()
    linked_titles: set[str] = set()
    saw_iowa = False

    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()

        for offset in range(0, len(days), batch_size):
            batch = days[offset : offset + batch_size]
            titles = [page_title(day) for day in batch]
            pages = fetch_wikitext(titles, user_agent)

            for day, title in zip(batch, titles):
                wikitext = pages.get(title)
                if not wikitext:
                    stats["days_missing"] += 1
                    stats["missing_dates"].append(day.isoformat())
                    continue
                if extract_body(wikitext) is None:
                    stats["days_without_markers"] += 1
                    stats["pages_without_markers"].append(title)
                    continue

                stats["days_found"] += 1
                for row in parse_events(wikitext, day, title):
                    writer.writerow(row)
                    stats["rows"] += 1
                    section_counts[row["section"] or "(none)"] += 1
                    links = [
                        part
                        for part in row["linked_articles"].split("|")
                        if part
                    ]
                    if links:
                        stats["rows_with_links"] += 1
                        linked_titles.update(links)
                    if row["date"] == "2024-01-15" and (
                        "Iowa" in row["text"] or "Houthi" in row["text"]
                    ):
                        saw_iowa = True

            handle.flush()
            done = min(offset + batch_size, len(days))
            print(
                f"Fetched {done}/{len(days)} days "
                f"({stats['rows']} items)...",
                flush=True,
            )
            if done < len(days) and delay > 0:
                time.sleep(delay)

    stats["unique_linked_articles"] = len(linked_titles)
    stats["sections"] = dict(section_counts.most_common())
    stats["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    stats["saw_2024_01_15_smoke_event"] = saw_iowa

    validate(stats, start, end)
    partial.replace(output)
    summary_path = output.with_name("current_events_summary.json")
    repo_root = Path(__file__).resolve().parent.parent
    try:
        stats["output"] = str(output.resolve().relative_to(repo_root))
    except ValueError:
        stats["output"] = str(output)
    published = {
        key: value
        for key, value in stats.items()
        if key != "saw_2024_01_15_smoke_event"
    }
    summary_path.write_text(
        json.dumps(published, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {stats['rows']} items to {output}")
    print(f"Saved summary to {summary_path}")
    return stats


def validate(stats: dict, start: date, end: date) -> None:
    """Fail the run if the download is too incomplete to use."""
    problems: list[str] = []
    requested = stats["days_requested"]
    found = stats["days_found"]
    if requested >= 30 and found < int(requested * 0.9):
        problems.append(
            f"only {found} of {requested} daily pages were found"
        )
    if requested >= 30 and stats["rows"] < requested:
        problems.append(
            f"only {stats['rows']} items for {requested} requested days"
        )
    span_days = (end - start).days + 1
    if span_days > 365 and start <= date(2024, 1, 15) <= end:
        if not stats["saw_2024_01_15_smoke_event"]:
            problems.append(
                "2024-01-15 did not contain the expected Iowa or Houthi item"
            )
    markerless = stats["days_without_markers"]
    if found and markerless > max(5, int(0.02 * (found + markerless))):
        problems.append(
            f"{markerless} pages were missing the news-item markers"
        )
    if problems:
        raise RuntimeError(
            "Current Events collection failed validation: "
            + "; ".join(problems)
        )


def run_self_test() -> None:
    fixture = """
{{Current events|year=2024|month=01|day=15|content=
<!-- All news items below this line -->
'''Armed conflicts and attacks'''
*[[Israeli–Palestinian conflict]]
**[[Israel–Hamas war]]
***[[Red Sea crisis]]
****[[Houthi movement|Houthi]] militants launch a missile at the [[Marshall Islands]]-flagged bulk carrier ''Gibraltar Eagle'' in the [[Gulf of Aden]]. [https://apnews.com/article/example (AP)]
****See also [[Category:2024]] and [[File:Example.jpg]] and [[fr:Paris]] and [[The Lord of the Rings: The Fellowship of the Ring]].
'''Sports'''
*[[2023–24 Premier League]]
**English clubs [[Everton F.C.|Everton]] are charged by the league. [https://www.bbc.co.uk/sport/football/67978537 (BBC Sport)]
<!-- All news items above this line -->}}
"""
    rows = parse_events(
        fixture,
        date(2024, 1, 15),
        "Portal:Current events/2024 January 15",
    )
    by_text = {row["text"]: row for row in rows}
    houthi = next(row for text, row in by_text.items() if "Gibraltar Eagle" in text)
    if houthi["section"] != "Armed conflicts and attacks":
        raise AssertionError(houthi)
    if houthi["depth"] != "4":
        raise AssertionError(houthi)
    houthi_links = houthi["linked_articles"].split("|")
    if houthi_links != ["Houthi movement", "Marshall Islands", "Gulf of Aden"]:
        raise AssertionError(houthi_links)
    context = houthi["context_articles"].split("|")
    if context != [
        "Israeli–Palestinian conflict",
        "Israel–Hamas war",
        "Red Sea crisis",
    ]:
        raise AssertionError(context)
    if "(AP)" in houthi["text"] or "''" in houthi["text"]:
        raise AssertionError(houthi["text"])
    if houthi["source_urls"] != "https://apnews.com/article/example":
        raise AssertionError(houthi["source_urls"])

    extra = next(
        row for row in rows if "Lord of the Rings" in row["linked_articles"]
    )
    extra_links = extra["linked_articles"].split("|")
    if "Category:2024" in extra_links or "File:Example.jpg" in extra_links:
        raise AssertionError(extra_links)
    if "Paris" in extra_links or extra_links == ["fr:Paris"]:
        raise AssertionError(extra_links)
    if "The Lord of the Rings: The Fellowship of the Ring" not in extra_links:
        raise AssertionError(extra_links)

    everton = next(row for row in rows if "Everton" in row["text"])
    if everton["section"] != "Sports":
        raise AssertionError(everton)
    if everton["linked_articles"] != "Everton F.C.":
        raise AssertionError(everton["linked_articles"])
    if everton["context_articles"] != "2023–24 Premier League":
        raise AssertionError(everton["context_articles"])
    if "(BBC Sport)" in everton["text"]:
        raise AssertionError(everton["text"])

    old = """
<!-- All news items below this line -->
;Science and technology
*The [[black hole]] in the [[V404 Cygni]] system wakes up after 26 years. [http://example.com/x (MSN)]
<!-- All news items above this line -->
"""
    old_rows = parse_events(old, date(2015, 7, 1), "Portal:Current events/2015 July 1")
    if len(old_rows) != 1:
        raise AssertionError(old_rows)
    if old_rows[0]["section"] != "Science and technology":
        raise AssertionError(old_rows[0])
    if old_rows[0]["linked_articles"] != "black hole|V404 Cygni":
        raise AssertionError(old_rows[0]["linked_articles"])
    if old_rows[0]["text"] != (
        "The black hole in the V404 Cygni system wakes up after 26 years."
    ):
        raise AssertionError(old_rows[0]["text"])

    cited = (
        "The [[Episcopal Church (United States)|Episcopal Church]] adopts a liturgy. "
        "[https://example.com/a (General Convention)], "
        "[http://example.com/b (NBC News)]"
    )
    cited_rows = parse_events(
        "<!-- All news items below this line -->\n"
        f"* {cited}\n"
        "<!-- All news items above this line -->\n",
        date(2015, 7, 1),
        "Portal:Current events/2015 July 1",
    )
    if cited_rows[0]["text"] != "The Episcopal Church adopts a liturgy.":
        raise AssertionError(cited_rows[0]["text"])
    if cited_rows[0]["source_urls"] != "https://example.com/a|http://example.com/b":
        raise AssertionError(cited_rows[0]["source_urls"])

    shortened = """
{{Current events|year=2025|month=04|day=1|content=
<!-- All news items below this line -->
'''Science and technology'''
*[[SpaceX]] launches [[Fram2]]. [https://example.com/fram (The New York Times)]
<!-- All news items above this -->}}
"""
    short_rows = parse_events(
        shortened,
        date(2025, 4, 1),
        "Portal:Current events/2025 April 1",
    )
    if len(short_rows) != 1:
        raise AssertionError(short_rows)
    if short_rows[0]["text"] != "SpaceX launches Fram2.":
        raise AssertionError(short_rows[0]["text"])
    if short_rows[0]["section"] != "Science and technology":
        raise AssertionError(short_rows[0])

    misplaced = """
{{Current events|year=2019|month=01|day=9|content=
;Disasters and accidents
*A [[Dassault Mirage 2000]] is found in [[France]].
<!-- All news items below this line -->
}}
"""
    misplaced_rows = parse_events(
        misplaced,
        date(2019, 1, 9),
        "Portal:Current events/2019 January 9",
    )
    if len(misplaced_rows) != 1 or "France" not in misplaced_rows[0]["text"]:
        raise AssertionError(misplaced_rows)
    if misplaced_rows[0]["section"] != "Disasters and accidents":
        raise AssertionError(misplaced_rows[0])

    if page_title(date(2024, 1, 15)) != "Portal:Current events/2024 January 15":
        raise AssertionError(page_title(date(2024, 1, 15)))
    if normalize_title("World_War_II") != "World War II":
        raise AssertionError(normalize_title("World_War_II"))

    print("Parser self-test passed.")


def main(argv: list[str] | None = None) -> None:
    run_self_test()
    args = parse_args(argv)
    if args.self_test:
        return

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    print(
        f"Collecting Current Events from {start.isoformat()} "
        f"through {end.isoformat()}"
    )
    collect(
        start=start,
        end=end,
        output=args.output,
        batch_size=args.batch_size,
        delay=args.delay,
        user_agent=args.user_agent,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - top-level CLI report
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
