#!/usr/bin/env python3
"""Validation-only search for a new-page burst rule on top of the frozen event CNN.

The CNN never scores a day until 14 days in its 56-day window are observed, so a
page that appears because of an event is invisible to it. This script tries a
handful of burst rules for those days. It scores validation only. It does not
read the test split and does not write model files.
"""

from __future__ import annotations

import json

import numpy as np

import class_models as cm
import event_cnn as ec

FROZEN = {"kind": "peak", "probability": 0.85, "fold": 3.0, "cap": 8}


def debut_candidates(pack):
    views = pack["views"]
    observed = pack["observed"]
    enough = pack["enough"]
    peak = ec.local_peak_mask(views, observed)
    found = []
    history = []
    for index in range(cm.N_DAYS):
        if not observed[index]:
            continue
        prior = len(history)
        median = float(np.median(history[-28:])) if prior >= 3 else None
        if peak[index] and not enough[index]:
            found.append((index, float(views[index]), median, prior))
        history.append(float(views[index]))
    return found


def spike_row(article, index, views, fold):
    day = cm.EPOCH + __import__("datetime").timedelta(days=int(index))
    iso = day.isoformat()
    return {
        "article": article,
        "method": "event_cnn",
        "start_date": iso,
        "end_date": iso,
        "peak_date": iso,
        "peak_views": round(views, 2),
        "peak_fold": "" if fold is None else round(fold, 2),
        "score": 1.0,
        "days": 1,
        "spike_type": "sudden",
        "baseline_kind": "debut",
    }


def accept(candidate, minimum, ratio, early, prior_cap):
    _index, views, median, prior = candidate
    if prior > prior_cap:
        return False
    if prior < 3:
        return views >= early
    return views >= minimum and median and views >= ratio * median


def combined_spikes(records, prepared):
    import math
    from datetime import timedelta

    spikes = ec.spikes_from_records(records, FROZEN)
    owned = {(spike["article"], spike["peak_date"]) for spike in spikes}
    for article in records:
        pack = prepared[article]
        for index in ec.debut_indices(pack):
            iso = (cm.EPOCH + timedelta(days=int(index))).isoformat()
            if (article, iso) in owned:
                continue
            views = float(pack["views"][index])
            level = pack["level"][index]
            fold = None
            if math.isfinite(float(level)):
                seasonal = math.expm1(float(level))
                if seasonal > 1e-6:
                    fold = views / seasonal
            spikes.append(spike_row(article, index, views, fold))
            owned.add((article, iso))
    return spikes


def score_once(name, series, split, labels, indexed, prepared, neighbors, lifts, runtime):
    records = ec.score_split_articles(
        runtime["model"], runtime["device"], prepared, split, neighbors, lifts, {}, name
    )
    titles = ec.titles_for(split, indexed, name)
    return cm.score_split(combined_spikes(records, prepared), labels, titles), combined_spikes(records, prepared)


def write_test():
    """Score the frozen debut rule on test once. The rule is not chosen here."""
    series, split = cm.load_event_views()
    labels, indexed = cm.load_label_index()
    prepared = ec.prepare_all(series)
    lifts = {article: pack["lift"] for article, pack in prepared.items()}
    neighbors = cm.build_neighbors(series.keys())
    runtime = ec.load_runtime()
    validation, _validation_spikes = score_once(
        "validation", series, split, labels, indexed, prepared, neighbors, lifts, runtime
    )
    print(
        f"validation check  P {validation['precision']:.4f}  R {validation['recall']:.4f}  "
        f"F1 {validation['f1']:.4f}",
        flush=True,
    )
    if abs(validation["f1"] - 0.3111) > 0.002:
        raise SystemExit("Validation F1 does not match the frozen rule. Test was not scored.")
    test_metrics, test_spikes = score_once(
        "test", series, split, labels, indexed, prepared, neighbors, lifts, runtime
    )
    path = cm.ROOT / "results" / "debut_metrics.json"
    payload = {
        "scope": (
            "Event-cohort pages. The event CNN threshold is unchanged. "
            "A young-page burst rule was chosen on validation only and then scored once on test."
        ),
        "debut_rule": ec.DEBUT_RULE,
        "cnn_rule": FROZEN,
        "validation_event_pages": {"event_cnn": validation},
        "test_event_pages": {"event_cnn": test_metrics},
    }
    path.write_text(json.dumps(cm.json_ready(payload), indent=2) + "\n", encoding="utf-8")
    det = __import__("detector")
    spikes_path = cm.ROOT / "data" / "processed" / "debut_spikes.csv"
    det.write_spikes(spikes_path, test_spikes)
    print(
        f"test  P {test_metrics['precision']:.4f}  R {test_metrics['recall']:.4f}  "
        f"F1 {test_metrics['f1']:.4f}  spikes {test_metrics['spikes']}  "
        f"max days {test_metrics['max_spike_days']}",
        flush=True,
    )
    print(f"wrote {path}", flush=True)
    print(f"wrote {spikes_path}", flush=True)


def main():
    series, split = cm.load_event_views()
    labels, indexed = cm.load_label_index()
    prepared = ec.prepare_all(series)
    lifts = {article: pack["lift"] for article, pack in prepared.items()}
    neighbors = cm.build_neighbors(series.keys())
    runtime = ec.load_runtime()
    records = ec.score_split_articles(
        runtime["model"], runtime["device"], prepared, split, neighbors, lifts, {}, "validation"
    )
    titles = ec.titles_for(split, indexed, "validation")
    base = ec.spikes_from_records(records, FROZEN)
    base_metrics = cm.score_split(base, labels, titles)
    print(
        f"frozen  P {base_metrics['precision']:.4f}  R {base_metrics['recall']:.4f}  "
        f"F1 {base_metrics['f1']:.4f}  spikes {base_metrics['spikes']}",
        flush=True,
    )
    owned = {(spike["article"], spike["peak_date"]) for spike in base}
    debuts = {
        article: debut_candidates(prepared[article])
        for article in records
        if article in prepared
    }
    cold_events = 0
    labeled = 0
    for article in titles:
        days = indexed.get(article) or []
        pack = prepared.get(article)
        for day in days:
            labeled += 1
            if pack is None or not pack["enough"][day]:
                cold_events += 1
    print(f"validation events {labeled}  event day has under 14 observed days in window {cold_events}", flush=True)

    best = None
    for prior_cap in (13, 6):
        for minimum in (80, 200, 500):
            for ratio in (4, 8, 15):
                for early in (0, 400, 1000):
                    added = []
                    for article, candidates in debuts.items():
                        picked = [
                            item for item in candidates
                            if accept(item, minimum, ratio, early, prior_cap)
                        ]
                        picked.sort(key=lambda item: item[1], reverse=True)
                        for index, views, _median, _prior in picked[:2]:
                            iso = (cm.EPOCH + __import__("datetime").timedelta(days=int(index))).isoformat()
                            if (article, iso) in owned:
                                continue
                            added.append(spike_row(article, index, views, None))
                    metrics = cm.score_split(base + added, labels, titles)
                    row = (metrics["f1"], metrics["precision"], prior_cap, minimum, ratio, early, len(added), metrics)
                    if best is None or (row[0], row[1]) > (best[0], best[1]):
                        best = row
                    if metrics["f1"] >= base_metrics["f1"] + 0.005:
                        print(
                            f"  cap{prior_cap} min{minimum} x{ratio} early{early}  "
                            f"added {len(added)}  F1 {metrics['f1']:.4f}  "
                            f"P {metrics['precision']:.4f}  R {metrics['recall']:.4f}",
                            flush=True,
                        )
    f1, precision, prior_cap, minimum, ratio, early, added, metrics = best
    print(
        f"best  cap{prior_cap} min{minimum} x{ratio} early{early}  added {added}  "
        f"P {precision:.4f}  R {metrics['recall']:.4f}  F1 {f1:.4f}  "
        f"delta {f1 - base_metrics['f1']:+.4f}",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        write_test()
    else:
        main()
