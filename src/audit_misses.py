"""Classify missed test dates using the same features and trees as the website."""
from __future__ import annotations

import csv
from collections import Counter
import json
from tempfile import NamedTemporaryFile

from pathlib import Path

import archive
import context_model as cm
import peak_model as pm
import train_peaks as tp

OUTPUT = cm.METRICS.with_name("context_misses.csv")


def classify(values, scored, day, broad):
    """A date is covered if any peak in its five-day window clears the cutoff."""
    window = values[max(0,day-tp.WINDOW):day+tp.WINDOW+1]
    if not (window >= 0).any():
        return "missing", None
    candidates = [s for i,s in scored.items() if abs(day-i) <= tp.WINDOW]
    if not candidates:
        return "candidate", None
    best = max(candidates, key=lambda s: s["score"])
    if best["flagged"]:
        return "covered", best
    return ("broad" if best["score"] >= broad else "threshold"), best


def audit():
    series = archive.load_archive()
    groups, _ = tp.partitions(list(series))
    reference = cm.Reference(series)
    model = pm.load_model(cm.METHOD)
    if model["gap"]:
        raise ValueError("The breakdown assumes no additional peak suppression.")
    names = list(series)
    rows = []
    for page, dates in groups["test"].items():
        title = names[page]
        values = series[title]
        scored = pm.score_points(archive.points(values), cm.METHOD, title=title, reference=reference)
        candidates = {(p["date"]-archive.START).days:p for p in scored if p["score"] is not None}
        for stamp in sorted(dates):
            day = (stamp-archive.START).days
            reason, best = classify(values, candidates, day, model["profiles"]["broad"])
            if reason == "covered":
                continue
            rows.append((title, stamp.isoformat(), reason, best["date"].isoformat() if best else "",
                         round(best["score"],6) if best else ""))
    report = json.loads(cm.METRICS.read_text())["test"]
    if len(rows) != report["balanced"]["missed_events"] or (
            sum(row[2] != "broad" for row in rows) != report["broad"]["missed_events"]):
        raise ValueError("Missing dates disagree with saved benchmark.")
    with NamedTemporaryFile("w", newline="", encoding="utf-8", dir=OUTPUT.parent, delete=False) as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["article","date","reason","candidate_date","score"])
        writer.writerows(rows)
    Path(f.name).replace(OUTPUT)
    print(dict(Counter(row[2] for row in rows)))


if __name__ == "__main__":
    audit()
