#!/usr/bin/env python3
"""Local Wikipedia traffic explorer. Run with python src/prototype.py."""

from __future__ import annotations

import argparse
import csv
import functools
import gzip
import importlib.util
import json
import math
import os
import ssl
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import archive
import web_models
import context_model as cm
import evidence
import peak_model
from discovery import Discovery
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
from make_split import get_split

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ARTICLES = ROOT / "data" / "raw" / "articles.csv"
ARTICLES_V2 = ROOT / "data" / "raw" / "articles_v2.csv"
ROLES = ROOT / "data" / "processed" / "article_roles.csv"
CANDIDATES = ROOT / "data" / "processed" / "label_candidates.csv"
EVENT_LABELS = ROOT / "data" / "processed" / "event_page_labels.csv"
PAGEVIEWS_V2 = ROOT / "data" / "processed" / "pageviews_v2.csv.gz"
LABEL_SUMMARY = ROOT / "results" / "label_summary.json"
METRICS = ROOT / "results" / "metrics.json"
METRICS_V2 = ROOT / "results" / "metrics_v2.json"
NEURAL_METRICS = ROOT / "results" / "neural_metrics.json"
SWEEP = ROOT / "results" / "threshold_sweep.json"
SWEEP_V2 = ROOT / "results" / "threshold_sweep_v2.json"
USER_AGENT = "CSE881-wikipedia-anomaly-detection/1.0 (shaaban1@msu.edu)"
HOSTED = os.getenv("RENDER") == "true"
PORT = 8765
PREFERRED = (
    "Chandrayaan-3",
    "Indictment and arrest of Julian Assange",
    "2024 Mangaf building fire",
    "2024 Venezuelan presidential election protests",
)

CAFILE = Path("/etc/ssl/cert.pem")
SSL_CONTEXT = ssl.create_default_context(cafile=str(CAFILE)) if CAFILE.is_file() else ssl.create_default_context()
LOCK = threading.Lock()
SERIES = {}
SERIES_READY = False
SERIES_SOURCE = "local page-view file"


STATIC = {
    "/analysis.js": ("analysis.js", "text/javascript; charset=utf-8"),
    "/chart.js": ("chart.js", "text/javascript; charset=utf-8"),
    "/pulse.svg": ("pulse.svg", "image/svg+xml"),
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


def event_row(row):
    return {
        "date": row["date"],
        "role": row["role"],
        "link_role": row["link_role"],
        "section": row["section"],
        "text": row["text"],
        "use_in_main_score": row["use_in_main_score"] == "1",
    }


def load_catalog():
    roles = {row["article"]: row for row in read_csv(ROLES)}
    path = ARTICLES_V2 if ARTICLES_V2.is_file() else ARTICLES
    articles = []
    exact = {}
    folded = {}
    for row in read_csv(path):
        cohort = row.get("cohort") or "control"
        if cohort == "event":
            role = "specific"
        else:
            saved = roles.get(row["article"])
            role = saved["role"] if saved else "unlabeled"
        item = {
            "article": row["article"],
            "category": row.get("category") or "event",
            "role": role,
            "cohort": cohort,
            "split": get_split(row["article"]) if cohort == "event" else "control",
        }
        articles.append(item)
        exact[item["article"]] = item
        folded[normalize(item["article"])] = item
    return articles, exact, folded


def load_events():
    grouped = {}
    label_rows = 0
    for row in read_csv(EVENT_LABELS):
        grouped.setdefault(row["article"], []).append(event_row(row))
        label_rows += 1
    primary = set(grouped)
    for row in read_csv(CANDIDATES):
        if row["article"] in primary:
            continue
        grouped.setdefault(row["article"], []).append(event_row(row))
    return grouped, label_rows


def pins_for(articles, events):
    known = {item["article"]: item for item in articles}
    chosen = [title for title in PREFERRED if title in known]
    used = {known[title]["category"] for title in chosen}
    counts = []
    for article, rows in events.items():
        item = known.get(article)
        if item is None or item.get("cohort") != "event":
            continue
        counts.append((len(rows), article, item["category"]))
    for _, article, category in sorted(counts, key=lambda item: (-item[0], item[1])):
        if article in chosen or category in used:
            continue
        chosen.append(article)
        used.add(category)
        if len(chosen) >= 6:
            break
    return chosen[:6]


def chosen_threshold():
    for path in (SWEEP_V2, SWEEP):
        if not path.is_file():
            continue
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["chosen_threshold"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return THRESHOLD


def comparison_metrics():
    """Held-out scores for the expanded corpus, shaped for the page table."""
    if not METRICS_V2.is_file():
        if METRICS.is_file():
            return json.loads(METRICS.read_text(encoding="utf-8"))
        return None
    data = json.loads(METRICS_V2.read_text(encoding="utf-8"))
    methods = {}
    for name, block in data.get("test_event_pages", {}).items():
        methods[name] = {"overall": block}
    class_metrics = ROOT / "results" / "class_metrics.json"
    if class_metrics.is_file():
        extra = json.loads(class_metrics.read_text(encoding="utf-8"))
        for name, block in extra.get("test_event_pages", {}).items():
            if name == "seasonal_median_at_4.5" or not isinstance(block, dict) or "f1" not in block:
                continue
            methods[name] = {"overall": block}
    cnn_metrics = ROOT / "results" / "event_cnn_metrics.json"
    debut_metrics = ROOT / "results" / "debut_metrics.json"
    metrics_path = debut_metrics if debut_metrics.is_file() else cnn_metrics
    if metrics_path.is_file():
        extra = json.loads(metrics_path.read_text(encoding="utf-8"))
        for name, block in extra.get("test_event_pages", {}).items():
            if isinstance(block, dict) and "f1" in block:
                methods[name] = {"overall": block}
    peaks = {}
    if peak_model.METRICS_PATH.is_file():
        peaks = json.loads(peak_model.METRICS_PATH.read_text(encoding="utf-8"))
        for name, block in peaks["test_event_pages"].items():
            methods[name] = {"overall": block}
    context = {}
    if cm.METRICS.is_file():
        context = json.loads(cm.METRICS.read_text(encoding="utf-8"))
        methods[cm.METHOD] = {"overall":context["test"]["balanced"]}
    llm_explanation_top1 = None
    llm_metrics = ROOT / "results" / "llm_explanation_metrics.json"
    if llm_metrics.is_file():
        try:
            llm_explanation_top1 = json.loads(llm_metrics.read_text(encoding="utf-8")).get("explanation_top1")
        except (TypeError, ValueError, json.JSONDecodeError):
            llm_explanation_top1 = None
    explanation_top1 = None
    if NEURAL_METRICS.is_file():
        neural = json.loads(NEURAL_METRICS.read_text(encoding="utf-8"))
        if isinstance(neural.get("neural"), dict):
            methods["neural"] = {"overall": neural["neural"]}
        if neural.get("explanation_top1") is not None:
            explanation_top1 = float(neural["explanation_top1"])
    audit_path = ROOT / "results" / ("context_audit.json" if context else "peak_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    return {
        "audit": audit,
        "chosen_threshold": data.get("chosen_threshold", chosen_threshold()),
        "scope": "Held-out test event pages",
        "explanation_top1": explanation_top1,
        "llm_explanation_top1": llm_explanation_top1,
        "methods": methods,
        "peak_report": peaks,
        "context_report": context,
    }


def overview_payload(articles, events):
    summary = {}
    if not ARTICLES_V2.is_file() and LABEL_SUMMARY.is_file():
        summary = json.loads(LABEL_SUMMARY.read_text(encoding="utf-8"))
    cohorts = {}
    sizes = {}
    for item in articles:
        cohorts[item.get("cohort") or "control"] = cohorts.get(item.get("cohort") or "control", 0) + 1
        sizes[item["category"]] = sizes.get(item["category"], 0) + 1
    event_articles = cohorts.get("event", 0)
    return {
        "study_articles": len(articles) if ARTICLES_V2.is_file() else summary.get("study_articles", len(articles)),
        "labeled_articles": event_articles or summary.get("study_articles_with_any_portal_mention", 0),
        "specific_articles": event_articles or summary.get("specific_articles", 0),
        "main_score_rows": Handler.label_rows or summary.get("main_score_rows", 0),
        "category_sizes": sizes,
        "cohort_sizes": cohorts if ARTICLES_V2.is_file() else None,
        "pins": pins_for(articles, events),
        "metrics": comparison_metrics(),
        "available": available_methods(),
        "index_method": Handler.discovery.method,
        "featured": Handler.discovery.featured,
        "peaks": len(Handler.discovery.rows),
        "pages_with_peaks": len(Handler.discovery.titles),
        "pages_with_views": sum(1 for item in articles if item["available"]),
    }


def available_methods():
    methods = [METHOD_LOG, METHOD_RAW, "rolling_z"]
    methods[:0] = [name for name, path in peak_model.PATHS.items() if path.is_file() and (name != cm.METHOD or PAGEVIEWS_V2.is_file())]
    if (ROOT / "results/class_model.json").is_file():
        methods.extend(CLASS_METHODS)
        if (ROOT / "results/event_cnn.npz").is_file():
            methods.insert(1, "event_cnn")
    if (ROOT / "results/neural.npz").is_file():
        methods.append("neural")
    if web_models.BASELINES.is_file() or importlib.util.find_spec("statsmodels"):
        methods.append("stl")
    if web_models.BASELINES.is_file() or importlib.util.find_spec("sklearn"):
        methods.append("isolation_forest")
    return methods


def fold_on(points, peak_date):
    """Views that day divided by the median of earlier same weekdays."""
    if isinstance(peak_date, str):
        peak_date = datetime.strptime(peak_date[:10], "%Y-%m-%d").date()
    by_day = {day: views for day, views, observed in points if observed}
    views = by_day.get(peak_date)
    if views is None:
        return None
    history = []
    for week in range(1, 9):
        earlier = by_day.get(peak_date - timedelta(days=7 * week))
        if earlier is not None:
            history.append(earlier)
    if len(history) < 4:
        return None
    baseline = statistics.median(history)
    if baseline <= 1e-9:
        return None
    return views / baseline


def neighbor_jumps(article, peak_date, linked):
    """Use pages in these reports only. These comparisons never enter peak detection."""
    jumps = []
    for other in linked[:40]:
        cached = SERIES.get(other)
        if cached is None or other == article:
            continue
        fold = fold_on(points_from(cached), peak_date)
        if fold is not None and fold >= 2:
            jumps.append({"article": other, "fold": round(float(fold), 2)})
    jumps.sort(key=lambda item: item["fold"], reverse=True)
    return jumps[:4]


def points_from(stored):
    return stored if isinstance(stored, list) else archive.points(stored)


def ensure_series():
    global SERIES_READY, SERIES_SOURCE
    with LOCK:
        if SERIES_READY:
            return
        if PAGEVIEWS_V2.is_file():
            path = PAGEVIEWS_V2
            SERIES_SOURCE = "expanded page-view file"
            print(f"loading {path}", flush=True)
            SERIES.update(archive.load_archive())
        else:
            try:
                path = find_pageviews(None)
            except SystemExit:
                return
            SERIES_SOURCE = "local page-view file"
            print(f"loading {path}", flush=True)
            SERIES.update(load_pageviews(path))
        SERIES_READY = True
        print(f"Indexed {len(SERIES):,} article slots", flush=True)


@functools.lru_cache(maxsize=32)
def fetch_views(article):
    title = urllib.parse.quote(article.replace(" ", "_"), safe="")
    start = PAGEVIEW_START.strftime("%Y%m%d")
    end = PAGEVIEW_END.strftime("%Y%m%d")
    url = (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/{title}/daily/{start}/{end}"
    )
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    delay = 1.0
    payload = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=12, context=SSL_CONTEXT) as response:
                payload = json.load(response)
            break
        except urllib.error.HTTPError as exc:
            if exc.code in {400, 404}:
                raise LookupError("Wikipedia has no page-view data for that title in 2023–2025.") from exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 1:
                raise
            time.sleep(delay)
            delay *= 2
    if payload is None:
        raise LookupError("The page-view service did not answer. Try this article again in a moment.")
    points = []
    for item in payload.get("items", []):
        day = datetime.strptime(item["timestamp"][:8], "%Y%m%d").date()
        points.append((day, float(item["views"]), True))
    return sorted(points)


def series_for(article):
    ensure_series()
    with LOCK:
        cached = SERIES.get(article)
    if cached is not None:
        points = points_from(cached)
        if points:
            return points, SERIES_SOURCE
    if Handler.exact and (article in Handler.exact or normalize(article) in Handler.folded):
        raise LookupError("The archive has no observations for this page. Choose another title.")
    points = fetch_views(article)
    if not points:
        raise LookupError("Wikimedia returned no observations for that title.")
    return points, "Wikimedia pageviews API"


CLASS_METHODS = {
    "event_logistic": (
        "event classifier",
        "Train pages only. A day must already clear a seasonal lift, then a logistic model trained on portal dates has to agree.",
    ),
    "ewma_seasonal": (
        "weekly exponential smooth",
        "Time-series baseline: each weekday is an exponential smooth of earlier same-weekday log views.",
    ),
    "ridge_forecast": (
        "ridge forecast",
        "Regression baseline: log views predicted from lags and the weekday, then a robust residual.",
    ),
}


def score_method(points, method, article=None, profile="balanced"):
    threshold = chosen_threshold()
    if method in peak_model.PATHS:
        model = peak_model.load_model(method)
        if method == cm.METHOD:
            scored = peak_model.score_points(points, method, title=article, reference=Handler.reference,
                                             profile=profile)
            return (scored, "28-day geometric mean", f"{model['profiles'][profile]:g}",
                    "Context Boost compares the rise, recovery and rarity of a peak with traffic on "
                    "other training pages. It uses title words and calendar features. The baseline "
                    "uses the prior 28 days and needs four observations.")
        detail = ("Boosted trees rank peaks by their rise, recovery and rarity across this archive. "
                  if method == peak_model.METHOD else
                  "Boosted trees use peak shape and nearby traffic without archive-wide prominence features. ")
        return (peak_model.score_points(points, method), "28-day geometric mean", f"{model['threshold']:g}",
                detail + "The baseline uses the preceding 28 calendar days, with at least four observations.")
    if method == "neural":
        scored, threshold = web_models.neural_scores(points)
        return scored, "Neural forecast", str(threshold), "A 56-day convolutional forecast checks unusually large positive errors and requires at least 1.5× expected traffic."
    if method == "event_cnn":
        import class_models
        import event_cnn

        runtime = class_models.load_runtime()
        neighbor_points = []
        for other in runtime["neighbors"].get(article or "", []):
            cached = SERIES.get(other)
            if cached is not None:
                neighbor_points.append(points_from(cached))
        scored = event_cnn.score_points(points, neighbor_points, web=True)
        rule = json.loads((ROOT / "results/debut_metrics.json").read_text())["cnn_rule"]
        label = f"probability {rule['probability']} and fold {rule['fold']}"
        note = (
            "A dilated CNN trained on train pages. It flags a local peak only when the "
            "event head and the fold floor both clear the validation threshold. "
            "A young page can also be flagged on its first large burst."
        )
        return scored, "event CNN", label, note
    if method in CLASS_METHODS:
        import class_models
        runtime = class_models.load_runtime()
        neighbor_points = []
        linked = runtime["neighbors"].get(article or "", []) if method == "event_logistic" else []
        for other in linked:
            cached = SERIES.get(other)
            if cached is not None:
                neighbor_points.append(points_from(cached))
        scored = class_models.score_points(points, neighbor_points, method)
        kind, note = CLASS_METHODS[method]
        if method == "event_logistic":
            label = (
                f"probability {runtime['thresholds']['event_logistic_p']} "
                f"and seasonal z {runtime['thresholds']['event_logistic_z']}"
            )
        else:
            label = f"{runtime['thresholds'][method]:g}"
        return scored, kind, label, note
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


def point_payload(scored, observations):
    # Some baselines skip warm-up days. They are still real, observed traffic.
    by_date = {row["date"]: row for row in scored}
    points = []
    for day, count, observed in observations:
        if not observed:
            continue
        row = by_date.get(day, {"date": day, "views": count, "flagged": False, "score": None})
        baseline = row.get("seasonal_median", row.get("baseline"))
        fold = row.get("fold")
        if fold is not None and not math.isfinite(fold):
            fold = None
        points.append({
            "date": row["date"].isoformat(),
            "views": round(float(row["views"]), 2),
            "seasonal_median": None if baseline is None else round(float(baseline), 2),
            "score": round(float(row["score"]), 4) if row["score"] is not None else None,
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


@functools.lru_cache(maxsize=48)
def detect_article(article, method, profile="balanced"):
    if method not in available_methods():
        raise LookupError("This detector is unavailable. Select another model.")
    if profile != "balanced" and (method != cm.METHOD or profile not in ("broad", "focused")):
        raise LookupError("Unknown model profile.")
    points, source = series_for(article)
    archived = method in ("stl", "isolation_forest") and web_models.BASELINES.is_file()
    if archived and article in SERIES:
        spikes = web_models.baseline_spikes(article, method)
        baseline_kind, threshold_label, note = (
            ("STL level", "3", "Saved weekly STL detections from the full study.")
            if method == "stl" else
            ("article median", "top 1% of the training sample", "Saved Isolation Forest detections from the study's shared forest.")
        )
        note += " Only merged peak dates are marked. The daily baseline was not saved."
        scored = [dict(date=datetime.fromisoformat(r["peak_date"]).date(), views=r["peak_views"],
                       score=r["score"], fold=r["peak_fold"] or None, flagged=True) for r in spikes]
    elif archived and HOSTED:
        raise LookupError("This detector has results only for archived articles.")
    else:
        scored, baseline_kind, threshold_label, note = score_method(points, method, article, profile)
        if method in peak_model.PATHS:
            spikes = [merge_spikes(article, [row], method)[0] for row in scored if row["flagged"]]
        elif method == "event_cnn":
            import event_cnn
            spikes = event_cnn.single_day_spikes(article, scored)
        else:
            spikes = merge_spikes(article, scored, method=method)
    payload = {
        "article": article,
        "source": source,
        "method": method,
        "baseline_kind": baseline_kind,
        "profile": profile,
        "threshold_label": threshold_label,
        "note": note,
        "points": point_payload(scored, points),
        "spikes": spike_payload(spikes),
    }
    return payload


CHECK_LOCK = threading.Lock()


@functools.lru_cache(maxsize=32)
def detector_dates(article, profile):
    dates = {}
    for method in available_methods():
        try:
            data = detect_article(article, method, profile if method == cm.METHOD else "balanced")
            dates[method] = tuple(row["peak_date"] for row in data["spikes"])
        except Exception as exc:
            print("Detector unavailable:", method, type(exc).__name__, flush=True)
            dates[method] = None
    return dates


def agreement(article, peak, profile):
    with CHECK_LOCK:
        methods = detector_dates(article, profile)
    day = datetime.fromisoformat(peak)
    result = {}
    for method, dates in methods.items():
        if dates is None:
            result[method] = {"status": "unavailable"}
            continue
        candidates = [(abs((datetime.fromisoformat(d)-day).days), d) for d in dates]
        distance, closest = min(candidates, default=(3, None))
        result[method] = {"status": "same" if distance == 0 else "near" if distance <= 2 else "miss",
                          "date": closest if distance <= 2 else None}
    return result


@functools.lru_cache(maxsize=1)
def missed_dates():
    """Join test labels to observed counts only in the post-detection review."""
    rows = read_csv(cm.METRICS.with_name("context_misses.csv"))
    for row in rows:
        title, stamp = row["article"], row["date"]
        position = (datetime.strptime(stamp,"%Y-%m-%d").date() - archive.START).days
        values = SERIES.get(title)
        row["traffic"] = [int(values[j]) if values is not None and 0 <= j < len(values)
                          and values[j] >= 0 else None for j in range(position-2, position+3)]
        mentions = [e["text"] for e in Handler.events.get(title, [])
                    if e["date"] == stamp and e["use_in_main_score"]]
        row["report"] = max(mentions, key=len, default="")
    return rows


class Handler(BaseHTTPRequestHandler):
    catalog = exact = folded = events = overview = discovery = None
    label_rows = 0
    reference = None

    @classmethod
    def prepare(cls):
        cls.catalog, cls.exact, cls.folded = load_catalog()
        cls.events, cls.label_rows = load_events()
        ensure_series()
        for item in cls.catalog:
            row = SERIES.get(item["article"])
            item["available"] = row is not None and (bool(row) if isinstance(row, list) else bool((row >= 0).any()))
        if cm.PATH.is_file() and PAGEVIEWS_V2.is_file():
            cls.reference = cm.Reference(SERIES, compact=HOSTED)
        cls.discovery = Discovery(cls.exact, cls.events, SERIES)
        cls.compressed_catalog = gzip.compress(json.dumps(
            {"articles": cls.catalog}, separators=(",", ":")).encode(), compresslevel=4)
        cls.overview = overview_payload(cls.catalog, cls.events)
        evidence.portal_by_date()

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/healthz":
            self.respond({"status": "ok"})
            return
        if url.path in STATIC:
            name, kind = STATIC[url.path]
            self.send((WEB / name).read_bytes(), kind)
            return
        query = dict(urllib.parse.parse_qsl(url.query))
        if url.path == "/api/articles":
            if "gzip" in self.headers.get("Accept-Encoding", ""):
                self.send(self.compressed_catalog, "application/json; charset=utf-8", encoded=True)
            else:
                self.respond({"articles": self.catalog})
        elif url.path == "/api/overview":
            self.respond(self.overview)
        elif url.path == "/api/misses":
            self.respond(missed_dates() if self.discovery.method == cm.METHOD else [])
        elif url.path == "/api/discover":
            page = query.get("page", "1")
            if not page.isdecimal() or len(page) > 6 or int(page) < 1:
                self.respond({"error": "Invalid page number."}, 400)
                return
            self.respond(self.discovery.search(
                query.get("q", "")[:255], query.get("category", ""), query.get("year", ""),
                query.get("sort", "views"), query.get("match", ""), int(page), query.get("split", "")))
        elif url.path in {"/api/detect", "/api/agreement", "/api/evidence", "/api/explain"}:
            self.analysis(url.path, query)
        else:
            self.respond({"error": "Not found."}, 404)

    def do_POST(self):
        if self.path != "/api/insight":
            self.respond({"error": "Not found."}, 404)
            return
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if HOSTED:
            expected = os.getenv("RENDER_EXTERNAL_HOSTNAME")
            allowed = bool(expected and host == expected and origin == f"https://{expected}")
        else:
            allowed = (host.split(":")[0] in {"localhost", "127.0.0.1"}
                       and origin in {None, f"http://{host}"})
        if not allowed or self.headers.get_content_type() != "application/json":
            self.respond({"error": "Ask a question from the WikiPulse website."}, 403)
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or len(length) > 5 or not 0 < int(length) <= 4096:
            self.respond({"error": "Invalid request size."}, 400)
            return
        try:
            query = json.loads(self.rfile.read(int(length)))
            if not isinstance(query, dict) or not all(isinstance(v, str) for v in query.values()):
                raise ValueError
        except ValueError:
            self.respond({"error": "Expected JSON text fields."}, 400)
            return
        self.analysis(self.path, query)

    def analysis(self, path, query):
        raw = query.get("article", "").strip()
        method = query.get("method", self.overview["available"][0])
        if not raw or len(raw) > 255 or any(ord(c) < 32 for c in raw):
            self.respond({"error": "Enter a valid Wikipedia title."}, 400)
            return
        item = self.exact.get(raw) or self.folded.get(normalize(raw)) or {}
        article = item.get("article", raw)
        try:
            detected = detect_article(article, method, query.get("profile", "balanced"))
            if path == "/api/detect":
                self.respond(dict(
                    detected, category=item.get("category", ""), role=item.get("role", ""),
                    cohort=item.get("cohort", ""), split=item.get("split", ""), events=self.events.get(article, []),
                    wikipedia="https://en.wikipedia.org/wiki/" + urllib.parse.quote(article.replace(" ", "_")),
                ))
                return
            peak = query.get("peak_date")
            spike = next((s for s in detected["spikes"] if s["peak_date"] == peak), None)
            if spike is None:
                raise LookupError("Select a detected peak for this article and model.")
            if path == "/api/agreement":
                self.respond(agreement(article, peak, detected["profile"]))
                return
            payload = evidence.context(detected, spike, neighbor_jumps)
            if path == "/api/insight":
                question = query.get("question", "").strip()
                if not 1 <= len(question) <= 300:
                    self.respond({"error": "Ask a question in at most 300 characters."}, 400)
                    return
                payload["facts"]["detectors_within_two_days"] = agreement(article, peak, detected["profile"])
                payload["facts"]["context_boost_profile"] = detected["profile"]
                payload = evidence.insight(payload, question, query.get("previous_question", ""))
            elif path == "/api/explain":
                # Keep older read-only clients useful without billing for a GET.
                rows = payload["sources"]
                best = rows[0] if rows else None
                payload.update(sentence=best, ranked=rows[:3], cached=False, cluster="",
                               confidence="low" if rows else "none",
                               reason=best["text"] if best else "No related Current Events entry found.")
            self.respond(payload)
        except LookupError as exc:
            self.respond({"error": str(exc)}, 404)
        except (urllib.error.URLError, TimeoutError):
            self.respond({"error": "Wikimedia could not be reached. Try a title in the local archive."}, 502)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.log_error("Analysis failed (%s)", type(exc).__name__)
            self.respond({"error": "Analysis failed. Try another detector or check the local model files."}, 502)

    def respond(self, payload, status=200):
        self.send(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(),
                  "application/json; charset=utf-8", status)

    def send(self, body, content_type, status=200, encoded=False):
        compress = not encoded and len(body) > 4096 and "gzip" in self.headers.get("Accept-Encoding", "")
        if compress:
            body = gzip.compress(body, compresslevel=2)
        self.send_response(status)
        self.send_header("Vary", "Accept-Encoding")
        if encoded or compress:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", PORT)) if HOSTED else PORT)
    args = parser.parse_args()
    Handler.prepare()
    host = "0.0.0.0" if HOSTED else "127.0.0.1"
    with ThreadingHTTPServer((host, args.port), Handler) as server:
        print(f"Open http://{host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
