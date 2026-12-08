#!/usr/bin/env python3
"""Rank a portal sentence for each neural test spike.

The view model is already frozen. This ranker is a linear model on two
features: token overlap with the spike description, and how close the
portal date is to the peak. It is fit only on spikes that have a labeled
sentence, and it is scored by whether that sentence is ranked first.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
SPIKES = ROOT / "data" / "processed" / "neural_spikes.csv"
EVENTS = ROOT / "data" / "processed" / "current_events.csv"
LABELS = ROOT / "data" / "processed" / "event_page_labels.csv"
OUTPUT = ROOT / "results" / "explanations.csv"
METRICS = ROOT / "results" / "neural_metrics.json"
TOKEN = re.compile(r"[a-z0-9]+")


def parse_day(value):
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


def tokens(text):
    return set(TOKEN.findall((text or "").lower()))


def load_events():
    by_day = defaultdict(list)
    with EVENTS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_day[row["date"][:10]].append(row["text"])
    return by_day


def load_labels():
    labels = defaultdict(set)
    with LABELS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["use_in_main_score"] == "1":
                labels[row["article"]].add(parse_day(row["date"]))
    return labels


def candidates(spike, events):
    peak = parse_day(spike["peak_date"])
    rows = []
    for offset in range(-3, 4):
        day = peak + timedelta(days=offset)
        for text in events.get(day.isoformat(), []):
            rows.append((day, text))
    rows.sort(key=lambda item: (abs((item[0] - peak).days), -len(item[1])))
    return rows[:40]


def features(spike, day, text):
    description = (
        f"{spike['article']}. Views rose to {spike['peak_fold']} times "
        f"the recent level on {spike['peak_date']}."
    )
    left = tokens(description)
    right = tokens(text)
    overlap = len(left & right) / len(left | right) if left and right else 0.0
    distance = abs((day - parse_day(spike["peak_date"])).days) / 3
    return [overlap, 1 - distance]


def matched(article, day, labels):
    days = labels.get(article, set())
    return any(abs((day - other).days) <= 2 for other in days)


def main():
    spikes = list(csv.DictReader(SPIKES.open(newline="", encoding="utf-8")))
    events = load_events()
    labels = load_labels()
    split = {
        row["article"]: row["split"]
        for row in csv.DictReader((ROOT / "data" / "processed" / "article_split.csv").open(newline="", encoding="utf-8"))
    }
    label_rows = [
        row for row in csv.DictReader(LABELS.open(newline="", encoding="utf-8"))
        if row["use_in_main_score"] == "1" and split.get(row["article"]) == "validation"
    ]
    train_x = []
    train_y = []
    for row in label_rows:
        spike = {"article": row["article"], "peak_date": row["date"], "peak_fold": ""}
        for day, text in candidates(spike, events):
            train_x.append(features(spike, day, text))
            train_y.append(1 if text == row["text"] else 0)
    if len(set(train_y)) < 2:
        raise SystemExit("The ranker needs both matched and unmatched sentences.")
    model = LogisticRegression(max_iter=400)
    model.fit(train_x, train_y)
    top1 = 0
    scored = 0
    written = []
    for spike in spikes:
        marked = []
        for day, text in candidates(spike, events):
            marked.append((day, text, features(spike, day, text), matched(spike["article"], day, labels)))
        if not marked:
            written.append({
                "article": spike["article"],
                "peak_date": spike["peak_date"],
                "peak_fold": spike["peak_fold"],
                "rank": 1,
                "event_date": "",
                "event_text": "",
                "score": "",
                "matched_label": "",
            })
            continue
        ranked = []
        for day, text, vector, is_label in marked:
            score = float(model.decision_function([vector])[0])
            ranked.append((score, day, text, is_label))
        ranked.sort(key=lambda item: -item[0])
        if any(item[3] for item in ranked):
            scored += 1
            if ranked[0][3]:
                top1 += 1
        for rank, (score, day, text, is_label) in enumerate(ranked[:3], start=1):
            written.append({
                "article": spike["article"],
                "peak_date": spike["peak_date"],
                "peak_fold": spike["peak_fold"],
                "rank": rank,
                "event_date": day.isoformat(),
                "event_text": text,
                "score": round(score, 4),
                "matched_label": "yes" if is_label else "",
            })
    if not written:
        raise SystemExit("No neural spikes to explain.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(written[0].keys()))
        writer.writeheader()
        writer.writerows(written)
    accuracy = top1 / scored if scored else None
    if METRICS.is_file():
        report = json.loads(METRICS.read_text(encoding="utf-8"))
        report["explanation_top1"] = None if accuracy is None else round(accuracy, 4)
        report["explanation_spikes_with_label"] = scored
        METRICS.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"explanation_top1": accuracy, "labeled_spikes": scored, "rows": len(written)}, indent=2))


if __name__ == "__main__":
    main()
