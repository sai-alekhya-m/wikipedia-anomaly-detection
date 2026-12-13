"""Fit Context Boost, select operating points and compare with the frozen Peak Boost."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import archive
import context_model as cm
import evaluate
import peak_model as pm
import train_peaks as tp


def samples(series):
    reference = cm.Reference(series)
    parts = []
    for i, (title, values) in enumerate(series.items()):
        days, x, baseline = pm.peak_features(values)
        full = np.column_stack([x, cm.extra_features(title, values, days, reference)])
        parts.append((days, full, baseline[days]))
        if i % 5000 == 0:
            print(f"Computed signals for {i:,} of {len(series):,} pages", flush=True)
    days, matrices, levels = zip(*parts)
    return tp.Samples(list(series), np.cumsum([0] + [len(i) for i in days]),
                      np.concatenate(days), np.vstack(matrices), np.concatenate(levels))


def operating_points(data, validation, scores, gap):
    """Select F0.5, F1 and F2 on validation. Keep the suppression rule fixed."""
    curve = []
    for step in range(5, 81):
        rule = {"gap": gap, "threshold": step / 100}
        spikes = tp.as_spikes(data, validation, scores, rule)
        result = tp.evaluate_group(data, validation, spikes)
        curve.append({"threshold": rule["threshold"], **{k: result[k] for k in
                      ("precision", "recall", "f1", "spikes", "covered_events")}})

    def choose(beta):
        def quality(row):
            p, r = row["precision"], row["recall"]
            return (1 + beta**2) * p * r / max(1e-12, beta**2 * p + r), p
        return max(curve, key=quality)["threshold"]

    return {"focused": choose(0.5), "balanced": choose(1), "broad": choose(2)}, curve


def paired_interval(data, pages, spikes):
    """Compare on the same resampled pages, including pages with no predictions."""
    names = {data.titles[i] for i in pages}
    groups = [defaultdict(list), defaultdict(list)]
    for s in spikes:
        groups[0][s["article"]].append(s)
    with tp.FEED.open(encoding="utf-8", newline="") as stream:
        for s in csv.DictReader(stream):
            if s["article"] in names:
                groups[1][s["article"]].append({"article": s["article"],
                                               "start_date": s["date"], "end_date": s["date"]})
    totals = np.zeros((len(pages), 2, 4), dtype=int)
    for row, (page, dates) in enumerate(pages.items()):
        name = data.titles[page]
        for m, grouped in enumerate(groups):
            counts = evaluate.score_method(grouped[name], {name: dates}, tp.WINDOW)
            totals[row, m] = [counts[k] for k in ("true_positive_spikes", "spikes", "covered_events", "labeled_events")]
    rng = np.random.default_rng(tp.SEED)
    draws = []
    for _ in range(1000):
        tp_count, n, hits, n_dates = totals[rng.integers(len(pages), size=len(pages))].sum(axis=0).T
        p, r = tp_count / np.maximum(1, n), hits / np.maximum(1, n_dates)
        f1 = 2*p*r / np.maximum(1e-12, p+r)
        draws.append(f1[0] - f1[1])
    return np.percentile(draws, [2.5,97.5]).round(4).tolist()


def fit(data, series):
    groups, categories = tp.partitions(data.titles)
    train, validation, test = (groups[k] for k in ("train", "validation", "test"))
    train_mask, y = tp.targets(data, train)
    validation_mask, _ = tp.targets(data, validation)
    estimator = HistGradientBoostingClassifier(
        learning_rate=.065, max_iter=320, max_leaf_nodes=19, l2_regularization=2,
        min_samples_leaf=55, early_stopping=False, random_state=tp.SEED,
    )
    print("Fitting on training candidates", len(y), flush=True)
    estimator.fit(data.X[train_mask], y)
    scores = np.zeros(len(data.X))
    scores[validation_mask] = estimator.predict_proba(data.X[validation_mask])[:, 1]
    rule = tp.choose_rule(data, validation, scores)
    profiles, curve = operating_points(data, validation, scores, rule["gap"])
    profiles["balanced"] = rule["threshold"]
    model = tp.export_trees(estimator, rule, pm.FEATURES + cm.EXTRA)
    model["profiles"] = profiles
    print("Frozen operating points", profiles, flush=True)
    for start in range(0, len(scores), 100000):
        idx = np.arange(start, min(start+100000, len(scores)))
        other = idx[~validation_mask[idx]]
        if len(other):
            scores[other] = estimator.predict_proba(data.X[other])[:, 1]
    check = np.random.default_rng(tp.SEED).choice(len(scores), min(2000, len(scores)), replace=False)
    np.testing.assert_allclose(pm.predict(model, data.X[check]), scores[check], atol=1e-10)

    report = {
        "description": "Historical peaks. Training titles supply reference traffic. Validation selects each profile.",
        "rule": rule, "profiles": profiles, "validation_curve": curve,
        "validation": {}, "test": {}, "by_category": {},
    }
    for name, threshold in profiles.items():
        for split, pages in (("validation", validation), ("test", test)):
            spikes = tp.as_spikes(data, pages, scores, dict(rule, threshold=threshold))
            report[split][name] = tp.evaluate_group(data, pages, spikes)
            print(name, split, report[split][name], flush=True)
    spikes = tp.as_spikes(data, test, scores, rule)
    report["test_article_bootstrap_95"] = tp.bootstrap(data, test, spikes)
    report["paired_f1_change_95"] = paired_interval(data, test, spikes)
    for category in sorted(set(categories.values())):
        pages = {i: dates for i, dates in test.items() if categories[data.titles[i]] == category}
        if pages:
            alerts = [s for s in spikes if categories[s["article"]] == category]
            report["by_category"][category] = tp.evaluate_group(data, pages, alerts)
    with TemporaryDirectory(dir=tp.RESULTS) as folder:
        def stage(path):
            return Path(folder) / path.name
        for dest, result in ((cm.PATH, model), (cm.METRICS, report)):
            stage(dest).write_text(json.dumps(result, allow_nan=False, indent=2 if dest == cm.METRICS else None)
                                   + "\n", encoding="utf-8")
        tp.write_index(stage(cm.INDEX), data, series, scores, rule)
        for path in (cm.PATH, cm.METRICS, cm.INDEX):
            stage(path).replace(path)


if __name__ == "__main__":
    views = archive.load_archive()
    with threadpool_limits(limits=4):
        fit(samples(views), views)
