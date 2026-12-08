#!/usr/bin/env python3
"""Interactive page for one article at a time.

Open http://127.0.0.1:8765. Choosing an article runs a detector and redraws
the series, the baseline, and the Current Events dates on one axis.
"""

from __future__ import annotations

import csv
import json
import math
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from baselines import isolation_forest_article, rolling_z_scores, stl_scores
from detector import (
    METHOD_LOG,
    METHOD_RAW,
    THRESHOLD,
    find_pageviews,
    load_pageviews,
    merge_spikes,
    score_series,
)
from labels import PAGEVIEW_END, PAGEVIEW_START

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ARTICLES = ROOT / "data" / "raw" / "articles.csv"
ROLES = ROOT / "data" / "processed" / "article_roles.csv"
CANDIDATES = ROOT / "data" / "processed" / "label_candidates.csv"
LABEL_SUMMARY = ROOT / "results" / "label_summary.json"
METRICS = ROOT / "results" / "metrics.json"
SWEEP = ROOT / "results" / "threshold_sweep.json"
USER_AGENT = "CSE881-wikipedia-anomaly-detection/1.0 (shaaban1@msu.edu)"
PORT = 8765
PREFERRED = (
    "2024 Mangaf building fire",
    "2024 Venezuelan presidential election protests",
)

CAFILE = Path("/etc/ssl/cert.pem")
SSL_CONTEXT = ssl.create_default_context(cafile=str(CAFILE)) if CAFILE.is_file() else ssl.create_default_context()
LOCK = threading.Lock()
SERIES = {}
SERIES_READY = False
DETECT_CACHE = {}

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalize(title):
    return " ".join(title.replace("_", " ").split()).casefold()


def load_catalog():
    roles = {row["article"]: row for row in read_csv(ROLES)}
    articles = []
    exact = {}
    folded = {}
    for row in read_csv(ARTICLES):
        role = roles.get(row["article"])
        item = {
            "article": row["article"],
            "category": row["category"],
            "role": role["role"] if role else "unlabeled",
        }
        articles.append(item)
        exact[item["article"]] = item
        folded[normalize(item["article"])] = item
    return articles, exact, folded


def load_events():
    grouped = {}
    for row in read_csv(CANDIDATES):
        grouped.setdefault(row["article"], []).append({
            "date": row["date"],
            "role": row["role"],
            "link_role": row["link_role"],
            "section": row["section"],
            "text": row["text"],
            "use_in_main_score": row["use_in_main_score"] == "1",
        })
    return grouped


def pins_for(articles, events):
    known = {item["article"] for item in articles}
    chosen = [title for title in PREFERRED if title in known]
    counts = {}
    categories = {item["article"]: item["category"] for item in articles}
    for article, rows in events.items():
        if article in known:
            counts.setdefault(article, 0)
            counts[article] += sum(1 for row in rows if row["use_in_main_score"])
    by_category = {category: [] for category in ("politics", "sports", "science", "disasters")}
    for article, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if count <= 0 or article in chosen:
            continue
        category = categories.get(article)
        if category in by_category and len(by_category[category]) < 1:
            by_category[category].append(article)
    for category in ("politics", "sports", "science", "disasters"):
        for article in by_category[category]:
            if article not in chosen:
                chosen.append(article)
    return chosen[:6]


def chosen_threshold():
    if SWEEP.is_file():
        try:
            return float(json.loads(SWEEP.read_text(encoding="utf-8"))["chosen_threshold"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return THRESHOLD
    return THRESHOLD


def overview_payload(articles, events):
    summary = {}
    if LABEL_SUMMARY.is_file():
        summary = json.loads(LABEL_SUMMARY.read_text(encoding="utf-8"))
    metrics = None
    if METRICS.is_file():
        metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    sizes = {}
    for item in articles:
        sizes[item["category"]] = sizes.get(item["category"], 0) + 1
    return {
        "study_articles": summary.get("study_articles", len(articles)),
        "labeled_articles": summary.get("study_articles_with_any_portal_mention", 0),
        "specific_articles": summary.get("specific_articles", 0),
        "main_score_rows": summary.get("main_score_rows", 0),
        "category_sizes": sizes,
        "pins": pins_for(articles, events),
        "metrics": metrics,
    }


def ensure_series():
    global SERIES_READY
    with LOCK:
        if SERIES_READY:
            return
        try:
            path = find_pageviews(None)
        except SystemExit:
            return
        print(f"loading {path}", flush=True)
        SERIES.update(load_pageviews(path))
        SERIES_READY = True
        print(f"loaded {len(SERIES)} articles", flush=True)


def fetch_views(article):
    title = urllib.parse.quote(article.replace(" ", "_"), safe="")
    start = PAGEVIEW_START.strftime("%Y%m%d")
    end = PAGEVIEW_END.strftime("%Y%m%d")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{title}/daily/{start}/{end}"
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    delay = 2.0
    payload = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as exc:
            if exc.code in {400, 404}:
                raise LookupError("Wikipedia has no page-view data for that title in 2023–2025.") from exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise
            time.sleep(delay)
            delay *= 2
    if payload is None:
        raise LookupError("The page-view service did not answer. Try this article again in a moment.")
    points = []
    for item in payload.get("items", []):
        day = datetime.strptime(item["timestamp"][:8], "%Y%m%d").date()
        points.append((day, float(item["views"]), True))
    return points


def series_for(article):
    ensure_series()
    with LOCK:
        cached = SERIES.get(article)
    if cached:
        return cached, "local page-view file"
    points = fetch_views(article)
    with LOCK:
        SERIES[article] = points
    return points, "Wikimedia pageviews API"


def score_method(points, method):
    threshold = chosen_threshold()
    if method == METHOD_LOG:
        scored = score_series(points, threshold, "log")
        return scored, "seasonal median", f"{threshold:g} and at least 1.5×", ""
    if method == METHOD_RAW:
        scored = score_series(points, THRESHOLD, "raw")
        return scored, "seasonal median", f"{THRESHOLD:g} on raw counts", "Ablation: the same weekday median, without the log transform or the 1.5× gate."
    if method == "rolling_z":
        return rolling_z_scores(points), "30-day mean", "3", "A day is flagged when it is three standard deviations above the previous 30 days."
    if method == "stl":
        scored = stl_scores(points)
        if scored is None:
            raise RuntimeError("statsmodels is not installed, so STL is unavailable.")
        return scored, "STL level", "3", "STL is fit on this article. Short gaps are filled. Longer gaps split the series."
    if method == "isolation_forest":
        scored = isolation_forest_article(points)
        if scored is None:
            raise RuntimeError("scikit-learn is not installed, so Isolation Forest is unavailable.")
        return scored, "article median", "top 1% of this article, and above its median", (
            "This fit uses only the selected article. The table at the top uses one Isolation Forest for the whole corpus."
        )
    raise LookupError("Unknown method.")


def point_payload(scored):
    points = []
    for row in scored:
        baseline = row.get("seasonal_median", row.get("baseline"))
        fold = row.get("fold")
        if fold is not None and not math.isfinite(fold):
            fold = None
        points.append({
            "date": row["date"].isoformat(),
            "views": round(float(row["views"]), 2),
            "seasonal_median": None if baseline is None else round(float(baseline), 2),
            "score": round(float(row["score"]), 4),
            "fold": None if fold is None else round(float(fold), 2),
            "flagged": bool(row["flagged"]),
        })
    return points


def spike_payload(spikes):
    cleaned = []
    for spike in spikes:
        item = dict(spike)
        if item.get("peak_fold") == "":
            item["peak_fold"] = None
        cleaned.append(item)
    return cleaned


def load_explanations():
    """Top portal sentences for neural spikes. Missing file means no change."""
    path = ROOT / "results" / "explanations.csv"
    if not path.is_file():
        return None
    grouped = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            grouped.setdefault(row["article"], []).append({
                "peak_date": row["peak_date"],
                "peak_fold": row["peak_fold"],
                "rank": int(row["rank"]),
                "event_date": row["event_date"],
                "event_text": row["event_text"],
                "score": row["score"],
                "matched_label": row["matched_label"],
            })
    return grouped


def detect_article(article, method):
    key = (article, method)
    with LOCK:
        cached = DETECT_CACHE.get(key)
    if cached:
        return cached
    points, source = series_for(article)
    scored, baseline_kind, threshold_label, note = score_method(points, method)
    spikes = merge_spikes(article, scored, method=method)
    payload = {
        "article": article,
        "source": source,
        "method": method,
        "baseline_kind": baseline_kind,
        "threshold_label": threshold_label,
        "note": note,
        "points": point_payload(scored),
        "spikes": spike_payload(spikes),
    }
    with LOCK:
        DETECT_CACHE[key] = payload
    return payload


class Handler(BaseHTTPRequestHandler):
    catalog = None
    exact = None
    folded = None
    events = None
    overview = None

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in STATIC:
            name, content_type = STATIC[parsed.path]
            body = (WEB / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/articles":
            self.respond({"articles": Handler.catalog})
            return
        if parsed.path == "/api/overview":
            self.respond(overview_payload(Handler.catalog, Handler.events))
            return
        if parsed.path == "/api/detect":
            query = urllib.parse.parse_qs(parsed.query)
            raw = (query.get("article") or [""])[0].strip()
            method = (query.get("method") or [METHOD_LOG])[0].strip() or METHOD_LOG
            item = Handler.exact.get(raw) or Handler.folded.get(normalize(raw))
            if item is None and not raw:
                self.respond({"error": "Enter an article title."}, 400)
                return
            article = item["article"] if item else raw
            try:
                payload = detect_article(article, method)
            except LookupError as exc:
                self.respond({"error": str(exc)}, 404)
                return
            except Exception as exc:
                self.respond({"error": str(exc)}, 502)
                return
            if item:
                payload = dict(payload)
                payload["category"] = item["category"]
                payload["role"] = item["role"]
            else:
                payload = dict(payload)
                payload["category"] = ""
                payload["role"] = ""
            payload["wikipedia"] = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(article.replace(" ", "_"))
            payload["events"] = Handler.events.get(article, [])
            explanations = load_explanations()
            if explanations is not None:
                payload["explanations"] = [
                    row for row in explanations.get(article, []) if row["rank"] <= 3
                ]
            self.respond(payload)
            return
        self.respond({"error": "Not found."}, 404)

    def respond(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print(fmt % args)


def main():
    Handler.catalog, Handler.exact, Handler.folded = load_catalog()
    Handler.events = load_events()
    ensure_series()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Open http://127.0.0.1:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
