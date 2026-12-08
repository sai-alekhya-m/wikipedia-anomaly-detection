#!/usr/bin/env python3
"""Seasonal-median spike detector.

This is the method the proposal says we implement ourselves. It does not
import an anomaly-detection library.

The main score uses log1p(views). For each article, today's level is the
median of log1p(views) on the same weekday over the previous eight weeks.
The residual is today's log views minus that median. A day is flagged when
the residual is positive, the view count is at least 1.5 times the seasonal
level, and the robust z-score is at least the threshold. The 1.5 gate stops
a flat series, where the MAD is zero, from flagging a tiny bump.

The raw-count score is still available as method raw_seasonal. It is the
earlier version: residual on the view counts themselves, no fold gate.

Flagged days that touch, or that have a single quiet day between them, become
one spike. A spike is sudden when the busiest day is one of the first two
days, and slow when the busiest day comes later.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import statistics
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPIKES_PATH = ROOT / "data" / "processed" / "spikes.csv"
SWEEP_PATH = ROOT / "results" / "threshold_sweep.json"
PAGEVIEW_CANDIDATES = (
    ROOT / "data" / "processed" / "pageviews_clean.csv.gz",
    ROOT / "data" / "processed" / "pageviews_clean.csv",
    ROOT / "data" / "raw" / "pageviews.csv.gz",
    ROOT / "data" / "raw" / "pageviews.csv",
)

LOOKBACK_WEEKS = 8
MIN_HISTORY = 4
MIN_EARLY_HISTORY = 7
RESIDUAL_WINDOW = 56
THRESHOLD = 3.5
MIN_FOLD = 1.5
LOG_SCALE_FLOOR = 0.1
MERGE_GAP = 1
SHORT_GAP = 3
ROBUST_SCALE = 0.6745
THRESHOLDS = (2.5, 3.0, 3.5, 4.0, 4.5)
METHOD_LOG = "seasonal_median"
METHOD_RAW = "raw_seasonal"

ARTICLE_COLUMNS = ("article", "article_title", "title")
DATE_COLUMNS = ("date", "day", "timestamp")
VIEW_COLUMNS = ("views", "pageviews", "view_count")
SPIKE_FIELDS = [
    "article",
    "method",
    "start_date",
    "end_date",
    "peak_date",
    "peak_views",
    "peak_fold",
    "score",
    "days",
    "spike_type",
    "baseline_kind",
]


def parse_day(value):
    text = value.strip()[:10].replace("/", "-")
    if len(text) == 8 and text.isdigit():
        return datetime.strptime(text, "%Y%m%d").date()
    return datetime.strptime(text, "%Y-%m-%d").date()


def pick_column(fieldnames, options, label):
    lookup = {name.lower(): name for name in fieldnames}
    for option in options:
        if option in lookup:
            return lookup[option]
    raise SystemExit(f"Could not find a {label} column. Looked for {options}. Found {list(fieldnames)}.")


def open_text(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open(newline="", encoding="utf-8")


def load_pageviews(path):
    with open_text(path) as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise SystemExit(f"{path} has no header.")
        article_col = pick_column(reader.fieldnames, ARTICLE_COLUMNS, "article")
        date_col = pick_column(reader.fieldnames, DATE_COLUMNS, "date")
        view_col = pick_column(reader.fieldnames, VIEW_COLUMNS, "view")
        series = {}
        for row in reader:
            article = (row.get(article_col) or "").strip()
            if not article or not (row.get(date_col) or "").strip():
                continue
            try:
                views = float(row[view_col])
            except (TypeError, ValueError):
                continue
            series.setdefault(article, []).append((parse_day(row[date_col]), views, True))
    for points in series.values():
        points.sort(key=lambda item: item[0])
    return series


def fill_short_gaps(points):
    """Keep observed days, and linearly fill holes of up to three days.

    Filled days are not scored and are not used as history. A longer hole
    stays a hole, so a three-week outage cannot invent a smooth ramp.
    """
    if not points:
        return []
    collapsed = {}
    for day, views, _observed in points:
        collapsed[day] = views
    observed = sorted(collapsed.items())
    filled = []
    for index, (day, views) in enumerate(observed):
        filled.append((day, views, True))
        if index + 1 == len(observed):
            break
        nxt, right = observed[index + 1]
        gap = (nxt - day).days - 1
        if 1 <= gap <= SHORT_GAP:
            for step in range(1, gap + 1):
                weight = step / (gap + 1)
                filled.append((day + timedelta(days=step), views + (right - views) * weight, False))
    return filled


def robust_z(residual, mad, scale_floor):
    scale = mad if mad > 1e-9 else scale_floor
    return ROBUST_SCALE * residual / scale


def finite_fold(views, seasonal_views):
    if seasonal_views > 1e-9:
        return views / seasonal_views
    if views > 0:
        return math.inf
    return 1.0


def score_series(points, threshold=THRESHOLD, transform="log"):
    """Score one article. Returns one dict per observed day that has enough history."""
    calendar = {day: (views, observed) for day, views, observed in fill_short_gaps(points)}
    residuals = {"same_weekday": {}, "early_page": {}}
    prior_observed = []
    scored = []
    for day in sorted(item_day for item_day, (_views, observed) in calendar.items() if observed):
        views, _observed = calendar[day]
        history = []
        for week in range(1, LOOKBACK_WEEKS + 1):
            earlier = calendar.get(day - timedelta(days=7 * week))
            if earlier and earlier[1]:
                history.append(earlier[0])
        baseline_kind = "same_weekday"
        weekday_history = history.copy()
        if len(history) < MIN_HISTORY:
            if transform != "log" or len(prior_observed) < MIN_EARLY_HISTORY:
                prior_observed.append(views)
                continue
            history = prior_observed
            baseline_kind = "early_page"
        if transform == "log":
            seasonal_level = statistics.median(math.log1p(value) for value in history)
            observed_level = math.log1p(views)
            seasonal_views = math.expm1(seasonal_level)
            scale_floor = LOG_SCALE_FLOOR
        else:
            seasonal_level = statistics.median(history)
            observed_level = views
            seasonal_views = seasonal_level
            scale_floor = max(1.0, 0.05 * abs(seasonal_views))
        residual = observed_level - seasonal_level
        prior_observed.append(views)
        baseline_residuals = residuals[baseline_kind]
        baseline_residuals[day] = residual
        recent = []
        for offset in range(1, RESIDUAL_WINDOW + 1):
            value = baseline_residuals.get(day - timedelta(days=offset))
            if value is not None:
                recent.append(value)
        if recent:
            center = statistics.median(recent)
            deviation = statistics.median(abs(value - center) for value in recent)
        else:
            center = 0.0
            deviation = 0.0
        score = robust_z(residual - center, deviation, scale_floor)
        fold = finite_fold(views, seasonal_views)
        # A pooled early baseline can mistake normal weekends for spikes.
        # If a prior same-weekday observation exists, require the same fold
        # lift against its median too. This is an additional safeguard.
        weekday_gate = (
            baseline_kind != "early_page" or not weekday_history
            or finite_fold(views, math.expm1(statistics.median(
                math.log1p(value) for value in weekday_history))) >= MIN_FOLD
        )
        scored.append({
            "baseline_kind": baseline_kind,
            "weekday_gate": weekday_gate,
            "date": day,
            "views": views,
            "seasonal_median": seasonal_views,
            "baseline": seasonal_views,
            "residual": residual,
            "score": score,
            "fold": fold,
            "flagged": False,
        })
    apply_threshold(scored, threshold, transform)
    return scored


def apply_threshold(scored, threshold, transform):
    for row in scored:
        lift = row["fold"] >= MIN_FOLD if transform == "log" else True
        row["flagged"] = row["score"] >= threshold and row["residual"] > 0 and lift and row.get("weekday_gate", True)
    return scored


def merge_spikes(article, scored, method=METHOD_LOG):
    """Turn adjacent flagged days into one spike."""
    flagged = [row for row in scored if row["flagged"]]
    if not flagged:
        return []
    groups = [[flagged[0]]]
    for row in flagged[1:]:
        gap = (row["date"] - groups[-1][-1]["date"]).days
        if gap <= MERGE_GAP + 1:
            groups[-1].append(row)
        else:
            groups.append([row])

    spikes = []
    for group in groups:
        peak = max(group, key=lambda row: row["views"])
        peak_offset = (peak["date"] - group[0]["date"]).days
        fold = peak.get("fold")
        if fold is None or not math.isfinite(fold):
            peak_fold = ""
        else:
            peak_fold = round(float(fold), 2)
        spikes.append({
            "article": article,
            "method": method,
            "start_date": group[0]["date"].isoformat(),
            "end_date": group[-1]["date"].isoformat(),
            "peak_date": peak["date"].isoformat(),
            "peak_views": round(peak["views"], 2),
            "peak_fold": peak_fold,
            "score": round(max(row["score"] for row in group), 4),
            "days": len(group),
            "spike_type": "sudden" if peak_offset <= 1 else "slow",
            "baseline_kind": peak.get("baseline_kind", ""),
        })
    return spikes


def detect(series, threshold=THRESHOLD, transform="log", method=METHOD_LOG):
    spikes = []
    for article in sorted(series):
        spikes.extend(merge_spikes(article, score_series(series[article], threshold, transform), method))
    return spikes


def write_spikes(path, spikes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPIKE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(spikes)


def find_pageviews(explicit):
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"Page-view file not found: {path}")
        return path
    for path in PAGEVIEW_CANDIDATES:
        if path.is_file():
            return path
    raise SystemExit(
        "No page-view file found. Expected data/processed/pageviews_clean.csv.gz "
        "or data/raw/pageviews.csv with columns article, date, views."
    )


def choose_threshold(scored_by_threshold):
    """Highest F1 wins. A tie goes to the threshold closest to 3.5."""
    def sort_key(item):
        threshold, metrics = item
        return (metrics["f1"], -abs(threshold - THRESHOLD))

    return max(scored_by_threshold, key=sort_key)[0]


def self_test():
    """A weekend pattern plus one planted spike. Only the planted day should flag."""
    start = date(2024, 1, 1)
    points = []
    for offset in range(120):
        day = start + timedelta(days=offset)
        views = 180.0 if day.weekday() >= 5 else 100.0
        if offset == 90:
            views = 2500.0
        points.append((day, views, True))
    scored = score_series(points, transform="log")
    flagged = [row["date"] for row in scored if row["flagged"]]
    planted = start + timedelta(days=90)
    if flagged != [planted]:
        raise AssertionError(f"expected only {planted}, flagged {flagged}")
    spikes = merge_spikes("Example", scored)
    if len(spikes) != 1 or spikes[0]["spike_type"] != "sudden" or not spikes[0]["peak_fold"]:
        raise AssertionError(spikes)
    quiet = [row for row in scored if row["date"].weekday() >= 5 and row["date"] != planted]
    if any(row["flagged"] for row in quiet):
        raise AssertionError("weekend seasonality was flagged")

    flat = []
    for offset in range(120):
        day = start + timedelta(days=offset)
        views = 140.0 if offset == 90 else 100.0
        flat.append((day, views, True))
    bumped = score_series(flat, transform="log")
    if any(row["flagged"] for row in bumped):
        raise AssertionError("a 1.4x bump on a flat series was flagged")
    raw = score_series(flat, transform="raw")
    if not any(row["flagged"] for row in raw):
        raise AssertionError("raw ablation should still flag the 1.4x bump")
    for spike_offset, expected_kind in ((7, "early_page"), (30, "same_weekday")):
        early = [(start + timedelta(days=i), 800.0 if i == spike_offset else 20.0, True)
                 for i in range(spike_offset + 1)]
        flags = [row for row in score_series(early) if row["flagged"]]
        assert len(flags) == 1 and flags[0]["date"] == start + timedelta(days=spike_offset)
        assert flags[0]["baseline_kind"] == expected_kind
        assert merge_spikes("Example", flags)[0]["baseline_kind"] == expected_kind
    flat_constant = [(start + timedelta(days=i), 100.0, True) for i in range(60)]
    assert not any(row["flagged"] for row in score_series(flat_constant))
    insufficient = [(start + timedelta(days=i), 800.0 if i == 6 else 20.0, True)
                    for i in range(7)]
    assert not score_series(insufficient)
    format_roundtrip()
    print("detector self-test passed (including early-page checks)")


def format_roundtrip():
    """Plain CSV and gzip CSV must load as the same series."""
    import tempfile
    text = "article,date,views\nExample,2024-01-01,3\nExample,2024-01-02,4\n"
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        plain = folder / "views.csv"
        packed = folder / "views.csv.gz"
        plain.write_text(text, encoding="utf-8")
        with gzip.open(packed, "wt", encoding="utf-8", newline="") as handle:
            handle.write(text)
        for path in (plain, packed):
            series = load_pageviews(path)
            if list(series) != ["Example"] or len(series["Example"]) != 2:
                raise AssertionError(f"{path.name} did not load the two view rows")


def main():
    parser = argparse.ArgumentParser(description="Detect page-view spikes with a seasonal median.")
    parser.add_argument("--pageviews", help="CSV with article, date, and views columns.")
    parser.add_argument("--threshold", type=float, help="Use this threshold instead of the F1 sweep.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    path = find_pageviews(args.pageviews)
    if "v2" in Path(path).name:
        raise SystemExit(
            "This entry point tunes on every article in the file, which leaks the test split. "
            "Score v2 data with src/person2_v2.py so the threshold is fit on non-test event pages only."
        )
    series = load_pageviews(path)
    print(f"read {path}")
    print(f"articles: {len(series)}")

    from evaluate import pack_method, prepare_labels

    labels = prepare_labels()
    by_threshold = {threshold: [] for threshold in THRESHOLDS}
    raw_spikes = []
    for index, (article, points) in enumerate(sorted(series.items()), start=1):
        scored = score_series(points, threshold=THRESHOLDS[0], transform="log")
        for threshold in THRESHOLDS:
            apply_threshold(scored, threshold, "log")
            by_threshold[threshold].extend(merge_spikes(article, scored, METHOD_LOG))
        raw_spikes.extend(merge_spikes(article, score_series(points, THRESHOLD, "raw"), METHOD_RAW))
        if index % 200 == 0 or index == len(series):
            print(f"scored {index}/{len(series)}", flush=True)

    sweep = {}
    ranked = []
    for threshold in THRESHOLDS:
        packed = pack_method(by_threshold[threshold], labels, window=2)
        sweep[f"{threshold:.1f}"] = packed
        ranked.append((threshold, packed["overall"]))
        print(
            f"threshold {threshold:.1f}: precision {packed['overall']['precision']:.3f}  "
            f"recall {packed['overall']['recall']:.3f}  F1 {packed['overall']['f1']:.3f}"
        )
    chosen = args.threshold if args.threshold is not None else choose_threshold(ranked)
    if chosen not in by_threshold:
        closest = min(THRESHOLDS, key=lambda threshold: abs(threshold - chosen))
        print(f"threshold {chosen} is not in the sweep; using spikes from {closest}")
        chosen_spikes = by_threshold[closest]
        chosen = closest
    else:
        chosen_spikes = by_threshold[chosen]

    write_spikes(SPIKES_PATH, chosen_spikes + raw_spikes)
    report = {
        "chosen_threshold": chosen,
        "min_fold": MIN_FOLD,
        "transform": "log1p",
        "rule": (
            "Highest F1 of spike precision and event recall on specific Current Events "
            "dates, inside a two-day window. A tie goes to the threshold closest to 3.5."
        ),
        "thresholds": sweep,
    }
    SWEEP_PATH.parent.mkdir(parents=True, exist_ok=True)
    import json
    SWEEP_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"chosen threshold: {chosen}")
    print(f"log spikes: {len(chosen_spikes)}  raw spikes: {len(raw_spikes)}")
    print(f"wrote {SPIKES_PATH}")
    print(f"wrote {SWEEP_PATH}")


if __name__ == "__main__":
    main()
