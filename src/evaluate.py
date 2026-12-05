#!/usr/bin/env python3
"""Score detectors against specific Current Events dates.

Precision and recall count different things, and the report keeps them apart.

Precision is the share of spikes on a labeled article whose dates overlap a
specific event, expanded by the match window. A spike on an article the
portal never linked is unexplained, not a false positive.

Recall is the share of specific event dates that fall inside some spike.
One spike can cover several dates, and several spikes can cover one date.
F1 is the harmonic mean of those two rates.

The main window is two days. Strong labels are a stricter slice: the title names a year, or at least
two distinct portal dates fall inside 90 days. A single incidental link,
such as one mention of Bureaucracy, stays in the full score only.
"""

from __future__ import annotations

import argparse
import csv
import re
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data" / "processed" / "label_candidates.csv"
ROLES = ROOT / "data" / "processed" / "article_roles.csv"
ARTICLES = ROOT / "data" / "raw" / "articles.csv"
SPIKES = ROOT / "data" / "processed" / "spikes.csv"
BASELINE_SPIKES = ROOT / "data" / "processed" / "baseline_spikes.csv"
SWEEP = ROOT / "results" / "threshold_sweep.json"
RESULTS = ROOT / "results" / "metrics.json"
CASES = ROOT / "results" / "case_studies.json"

MAIN_WINDOW = 2
STRONG_SPAN_DAYS = 90


def parse_day(value):
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def event_dates(candidates, main_only):
    dates = defaultdict(set)
    for row in candidates:
        if main_only and row["use_in_main_score"] != "1":
            continue
        dates[row["article"]].add(parse_day(row["date"]))
    return dates


def prepare_labels(labels_path=None, articles_path=None):
    label_file = Path(labels_path) if labels_path is not None else CANDIDATES
    article_file = Path(articles_path) if articles_path is not None else ARTICLES
    candidates = read_csv(label_file)
    roles = read_csv(ROLES) if labels_path is None else []
    articles = read_csv(article_file)
    if not candidates or not articles or (labels_path is None and not roles):
        raise SystemExit(f"Missing or empty label/article data: {label_file}, {article_file}")
    categories = defaultdict(set)
    for row in articles:
        categories[row["category"]].add(row["article"])
    specific = event_dates(candidates, main_only=True)
    every = event_dates(candidates, main_only=False)
    broad = defaultdict(set)
    for article, days in every.items():
        extra = days - specific.get(article, set())
        if extra:
            broad[article] = extra
    strong_articles = {
        row["article"]
        for row in roles
        if row["named_year"] == "1"
        or (int(row["span_days"]) <= STRONG_SPAN_DAYS and int(row["distinct_dates"]) >= 2)
    }
    if labels_path is not None:
        strong_articles = {
            article for article, days in specific.items()
            if re.search(r"(19|20)\d{2}", article)
            or (len(days) >= 2 and (max(days) - min(days)).days <= STRONG_SPAN_DAYS)
        }
    strong = {article: days for article, days in specific.items() if article in strong_articles}
    return {
        "candidates": candidates,
        "roles": roles,
        "categories": categories,
        "specific": specific,
        "broad": broad,
        "strong": strong,
    }


def matched(spike, events, window):
    if not events:
        return False
    start = parse_day(spike["start_date"]) - timedelta(days=window)
    end = parse_day(spike["end_date"]) + timedelta(days=window)
    return any(start <= day <= end for day in events)


def covered_days(spike, events, window):
    start = parse_day(spike["start_date"]) - timedelta(days=window)
    end = parse_day(spike["end_date"]) + timedelta(days=window)
    return {day for day in events if start <= day <= end}


def score_method(spikes, events, window):
    """Spike precision and event recall for one label set."""
    true_positive = 0
    false_positive = 0
    unexplained = 0
    covered = defaultdict(set)
    for spike in spikes:
        article_events = events.get(spike["article"])
        if article_events is None:
            unexplained += 1
            continue
        hit = covered_days(spike, article_events, window)
        if hit:
            true_positive += 1
            covered[spike["article"]].update(hit)
        else:
            false_positive += 1
    labeled_events = sum(len(days) for days in events.values())
    covered_events = sum(len(days) for days in covered.values())
    missed_events = labeled_events - covered_events
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = covered_events / labeled_events if labeled_events else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "spikes": len(spikes),
        "spikes_on_labeled_articles": true_positive + false_positive,
        "unexplained_spikes": unexplained,
        "true_positive_spikes": true_positive,
        "false_positive_spikes": false_positive,
        "labeled_events": labeled_events,
        "covered_events": covered_events,
        "missed_events": missed_events,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def by_category(spikes, events, categories, window):
    output = {}
    for category, articles in sorted(categories.items()):
        subset_spikes = [spike for spike in spikes if spike["article"] in articles]
        subset_events = {article: days for article, days in events.items() if article in articles}
        output[category] = score_method(subset_spikes, subset_events, window)
    return output


def pack_method(spikes, labels, window):
    combined = {
        article: labels["specific"].get(article, set()) | labels["broad"].get(article, set())
        for article in set(labels["specific"]) | set(labels["broad"])
    }
    return {
        "overall": score_method(spikes, labels["specific"], window),
        "by_category": by_category(spikes, labels["specific"], labels["categories"], window),
        "strong_labels": score_method(spikes, labels["strong"], window),
        "window_sensitivity": {
            str(size): score_method(spikes, labels["specific"], size) for size in (1, 2, 3)
        },
        "if_broad_bursts_were_included": score_method(spikes, combined, window),
    }


def event_text(candidates):
    """Prefer the portal sentence over a row that only repeats the title."""
    grouped = defaultdict(list)
    for row in candidates:
        grouped[(row["article"], row["date"])].append(row)
    chosen = {}
    for key, rows in grouped.items():
        context = [row for row in rows if row["link_role"] == "context" and row["text"].strip()]
        picked = context[0] if context else rows[0]
        chosen[key] = picked["text"].strip()
    return chosen


def case_studies(spikes, labels):
    texts = event_text(labels["candidates"])
    categories = {}
    for category, articles in labels["categories"].items():
        for article in articles:
            categories[article] = category
    ours = [spike for spike in spikes if spike["method"] == "seasonal_median"]
    ranked = sorted(ours, key=lambda spike: float(spike["score"] or 0), reverse=True)

    def blurb(article, day):
        return texts.get((article, day.isoformat()), "")

    hits = []
    seen_hits = set()
    false_positives = []
    seen_false = set()
    for spike in ranked:
        events = labels["specific"].get(spike["article"])
        if events is None:
            continue
        overlap = covered_days(spike, events, MAIN_WINDOW)
        record = {
            "article": spike["article"],
            "category": categories.get(spike["article"], ""),
            "start_date": spike["start_date"],
            "end_date": spike["end_date"],
            "peak_date": spike["peak_date"],
            "peak_views": spike["peak_views"],
            "peak_fold": spike["peak_fold"],
            "score": spike["score"],
            "spike_type": spike["spike_type"],
        }
        if overlap and spike["article"] not in seen_hits and len(hits) < 3:
            day = min(overlap)
            record["event_date"] = day.isoformat()
            record["event_text"] = blurb(spike["article"], day)
            hits.append(record)
            seen_hits.add(spike["article"])
        elif not overlap and spike["article"] not in seen_false and len(false_positives) < 2:
            false_positives.append(record)
            seen_false.add(spike["article"])
        if len(hits) == 3 and len(false_positives) == 2:
            break

    covered = defaultdict(set)
    for spike in ours:
        events = labels["specific"].get(spike["article"])
        if not events:
            continue
        covered[spike["article"]].update(covered_days(spike, events, MAIN_WINDOW))

    misses = []
    strong_first = sorted(
        labels["specific"].items(),
        key=lambda item: (item[0] not in labels["strong"], item[0]),
    )
    for article, days in strong_first:
        for day in sorted(days - covered.get(article, set())):
            misses.append({
                "article": article,
                "category": categories.get(article, ""),
                "event_date": day.isoformat(),
                "event_text": blurb(article, day),
                "strong_label": article in labels["strong"],
            })
            if len(misses) == 3:
                break
        if len(misses) == 3:
            break
    return {"hits": hits, "false_positives": false_positives, "misses": misses}


def main():
    parser = argparse.ArgumentParser(description="Evaluate legacy spikes or use explicit input paths.")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--articles", type=Path)
    parser.add_argument("--spikes", type=Path, default=SPIKES)
    parser.add_argument("--baseline-spikes", type=Path, default=BASELINE_SPIKES)
    parser.add_argument("--sweep", type=Path, default=SWEEP)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--cases", type=Path, default=CASES)
    args = parser.parse_args()
    if any((args.labels, args.articles, args.spikes != SPIKES, args.baseline_spikes != BASELINE_SPIKES, args.sweep != SWEEP)) and (args.output.resolve() == RESULTS.resolve() or args.cases.resolve() == CASES.resolve()):
        parser.error("Custom inputs require both a new --output and a new --cases path. For split-aware v2 evaluation, use src/person2_v2.py.")
    labels = prepare_labels(args.labels, args.articles)
    spikes = read_csv(args.spikes) + read_csv(args.baseline_spikes)
    if not spikes:
        raise SystemExit("No spikes yet. Run src/detector.py after the page-view file is in place.")

    methods = defaultdict(list)
    for spike in spikes:
        methods[spike["method"]].append(spike)

    sweep = {}
    chosen = None
    rule = ""
    if args.sweep.is_file():
        stored = json.loads(args.sweep.read_text(encoding="utf-8"))
        sweep = stored.get("thresholds", {})
        chosen = stored.get("chosen_threshold")
        rule = stored.get("rule", "")

    report = {
        "match_window_days": MAIN_WINDOW,
        "main_label": "specific articles only",
        "precision_definition": "spikes on labeled articles that overlap a specific event date",
        "recall_definition": "specific event dates covered by at least one spike",
        "f1_definition": "harmonic mean of spike precision and event recall",
        "chosen_threshold": chosen,
        "threshold_rule": rule,
        "strong_label_rule": "title contains a year, or at least two portal dates fall within 90 days",
        "threshold_sweep": sweep,
        "methods": {},
    }
    for method, rows in sorted(methods.items()):
        report["methods"][method] = pack_method(rows, labels, MAIN_WINDOW)

    cases = case_studies(spikes, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.cases.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.cases.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"wrote {args.cases}")
    for method, item in report["methods"].items():
        overall = item["overall"]
        strong = item["strong_labels"]
        print(
            f"{method}: precision {overall['precision']:.3f}  "
            f"recall {overall['recall']:.3f}  F1 {overall['f1']:.3f}  "
            f"strong F1 {strong['f1']:.3f}  spikes {overall['spikes']}"
        )


if __name__ == "__main__":
    main()
