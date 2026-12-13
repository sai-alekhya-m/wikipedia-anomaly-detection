#!/usr/bin/env python3
"""Download daily page views for the study articles.

One Wikimedia request covers 2023-01-01 through 2025-12-31 for one article.
Finished articles are appended to data/raw/pageviews.jsonl, so a second run
skips them. HTTP 404 and 400 stay out of the view counts. They are recorded
as missing instead of being written as zero.

--articles, --jsonl, and --missing override the paths below. The defaults
stay on the original 2,000-article download.
"""

from __future__ import annotations

import argparse
import json
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from labels import PAGEVIEW_END, PAGEVIEW_START

ROOT = Path(__file__).resolve().parent.parent
ARTICLES = ROOT / "data" / "raw" / "articles.csv"
JSONL = ROOT / "data" / "raw" / "pageviews.jsonl"
MISSING = ROOT / "data" / "raw" / "pageviews_missing.csv"
USER_AGENT = "CSE881-wikipedia-anomaly-detection/1.0 (shaaban1@msu.edu)"
WORKERS = 6
ATTEMPTS = 8
_CAFILE = Path("/etc/ssl/cert.pem")
SSL_CONTEXT = (
    ssl.create_default_context(cafile=str(_CAFILE))
    if _CAFILE.is_file()
    else ssl.create_default_context()
)


def resolve_path(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Download daily page views for the study articles.")
    parser.add_argument(
        "--articles",
        type=Path,
        default=ARTICLES,
        help="Article CSV with an article column. Default: data/raw/articles.csv",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=JSONL,
        help="Resume log. Titles stored as ok or missing are skipped. Default: data/raw/pageviews.jsonl",
    )
    parser.add_argument(
        "--missing",
        type=Path,
        default=MISSING,
        help="CSV of articles the API reported missing. Default: data/raw/pageviews_missing.csv",
    )
    return parser.parse_args(argv)


def read_titles(path=ARTICLES):
    import csv
    with path.open(newline="", encoding="utf-8") as handle:
        return [row["article"].strip() for row in csv.DictReader(handle) if row["article"].strip()]


def finished_titles(path=JSONL):
    done = {}
    if not path.is_file():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            article = record.get("article")
            status = record.get("status")
            if article and status in {"ok", "missing"}:
                done[article] = status
    return done


def write_missing(done, jsonl_path=JSONL, missing_path=MISSING):
    codes = {}
    if jsonl_path.is_file():
        with jsonl_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("status") == "missing":
                    codes[record.get("article")] = record.get("http_status") or 404
    missing_path.parent.mkdir(parents=True, exist_ok=True)
    with missing_path.open("w", newline="", encoding="utf-8") as handle:
        handle.write("article,http_status\n")
        for article in sorted(article for article, status in done.items() if status == "missing"):
            handle.write(f"{json_csv(article)},{codes.get(article, 404)}\n")


def json_csv(value):
    if any(character in value for character in ",\"\n"):
        return '"' + value.replace('"', '""') + '"'
    return value


def fetch(article):
    title = urllib.parse.quote(article.replace(" ", "_"), safe="")
    start = PAGEVIEW_START.strftime("%Y%m%d")
    end = PAGEVIEW_END.strftime("%Y%m%d")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{title}/daily/{start}/{end}"
    )
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    delay = 1.0
    last_error = "request failed"
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
                payload = json.load(response)
            points = []
            for item in payload.get("items", []):
                stamp = item["timestamp"][:8]
                points.append([f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}", int(item["views"])])
            return {"article": article, "status": "ok", "points": points}
        except urllib.error.HTTPError as exc:
            if exc.code in {400, 404}:
                return {"article": article, "status": "missing", "http_status": exc.code}
            last_error = f"HTTP {exc.code}"
            if exc.code == 429:
                delay = max(delay, 8)
            if exc.code not in {429, 500, 502, 503, 504} or attempt + 1 == ATTEMPTS:
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            last_error = str(exc)
            if attempt + 1 == ATTEMPTS:
                break
        time.sleep(delay)
        delay *= 2
    return {"article": article, "status": "error", "error": last_error}


def main(argv=None):
    args = parse_args(argv)
    articles_path = resolve_path(args.articles)
    jsonl_path = resolve_path(args.jsonl)
    missing_path = resolve_path(args.missing)
    titles = read_titles(articles_path)
    done = finished_titles(jsonl_path)
    pending = [title for title in titles if title not in done]
    print(f"articles: {len(titles)}  already stored: {len(done)}  to fetch: {len(pending)}")
    if not pending:
        write_missing(done, jsonl_path, missing_path)
        print(f"nothing to download. missing file: {missing_path}")
        return

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    errors = []
    completed = 0
    with jsonl_path.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(fetch, title): title for title in pending}
            for future in as_completed(futures):
                record = future.result()
                with lock:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    if record["status"] in {"ok", "missing"}:
                        done[record["article"]] = record["status"]
                    else:
                        errors.append(record)
                    completed += 1
                    if completed % 25 == 0 or completed == len(pending):
                        ok = sum(1 for status in done.values() if status == "ok")
                        missing = sum(1 for status in done.values() if status == "missing")
                        print(
                            f"fetched {completed}/{len(pending)}  "
                            f"ok {ok}  missing {missing}  errors {len(errors)}",
                            flush=True,
                        )
    write_missing(done, jsonl_path, missing_path)
    print(f"wrote {jsonl_path}")
    print(f"missing articles: {missing_path}")
    if errors:
        print(f"{len(errors)} articles still failed. Run this script again to retry them.")
        for record in errors[:10]:
            print(f"  {record['article']}: {record.get('error')}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
