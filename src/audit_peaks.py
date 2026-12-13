"""Recompute the reported test metrics from the discovery index and audit retrieval.

The reference text and portal links come from the same source. The retrieval
comparison checks consistency, not causality or the accuracy of generated prose.
No network, API key, or generated answers are needed.
"""
import csv
import json
from collections import Counter, defaultdict
from datetime import date

import context_model as cm
import evaluate
import evidence
from archive import ROOT
from discovery import INDEX

DATA = ROOT / "data/processed"
REPORT = ROOT / "results/peak_audit.json"


def audit(context=False):
    test = {row["article"] for row in evaluate.read_csv(DATA / "article_split.csv")
            if row["split"] == "test"}
    reference = defaultdict(list)
    for row in evaluate.read_csv(DATA / "event_page_labels.csv"):
        if row["article"] in test and row["use_in_main_score"] == "1":
            reference[row["article"]].append((date.fromisoformat(row["date"]), " ".join(row["text"].split())))
    events = {name: {d for d, _ in items} for name, items in reference.items()}
    counts = Counter()
    spikes = []
    index = cm.INDEX if context else INDEX
    with index.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            title, day = row["article"], row["date"]
            if title not in events:
                continue
            spikes.append({"article": title, "start_date": day, "end_date": day})
            target = date.fromisoformat(day)
            valid = {(d.isoformat(), text) for d, text in reference[title] if abs((d - target).days) <= 2}
            candidates = evidence.sources_for(title, day)
            pairs = [(s["date"], s["text"]) for s in candidates]
            counts["with_evidence"] += bool(candidates)
            if valid:
                counts["matched_alerts"] += 1
                counts["matched_with_evidence"] += bool(pairs)
                counts["exact_first"] += bool(valid.intersection(pairs[:1]))
                counts["exact_top_five"] += bool(valid.intersection(pairs))
            else:
                counts["unmatched_with_evidence"] += bool(pairs)
    by_window = {str(w): evaluate.score_method(spikes, events, window=w) for w in (0, 1, 2)}
    actual = by_window["2"]
    if context:
        saved = json.loads(cm.METRICS.read_text())["test"]["balanced"]
    else:
        saved = json.loads((ROOT / "results/peak_metrics.json").read_text())["test_event_pages"]["peak_boost"]
    if actual != saved or actual["true_positive_spikes"] != counts["matched_alerts"]:
        raise ValueError("The published peak index disagrees with the saved benchmark.")
    return {
        "note": ("Context Boost" if context else "Peak Boost") + " test alerts on event pages. Retrieval is checked against the same portal used to create labels.",
        "by_window_days": by_window,
        "retrieval": dict(counts),
    }


if __name__ == "__main__":
    report = json.dumps(audit(), indent=2)
    REPORT.write_text(report + "\n", encoding="utf-8")
    print(report)
    if cm.INDEX.is_file():
        report = json.dumps(audit(context=True), indent=2)
        REPORT.with_name("context_audit.json").write_text(report + "\n", encoding="utf-8")
        print(report)
