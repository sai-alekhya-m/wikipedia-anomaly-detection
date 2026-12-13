"""Fit and evaluate the archive detector, then build the site's discovery index."""
from __future__ import annotations

import csv
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import archive
import evaluate
import peak_model as pm
from make_split import get_split

ROOT = archive.ROOT
RESULTS = ROOT / "results"
DATA = ROOT / "data/processed"
FEED = RESULTS / "peak_index.csv"
SEED = 881
WINDOW = 2


@dataclass
class Samples:
    titles: list[str]
    offsets: np.ndarray
    day: np.ndarray
    X: np.ndarray
    baseline: np.ndarray

    def rows(self, page):
        return slice(self.offsets[page], self.offsets[page + 1])


def samples(series):
    features = []
    for j, values in enumerate(series.values()):
        day, x, baseline = pm.peak_features(values)
        features.append((day, x, baseline[day]))
        if j % 5000 == 0:
            print(f"Extracted {j:,} of {len(series):,} articles", flush=True)
    days, matrices, levels = zip(*features)
    return Samples(list(series), np.cumsum([0] + [len(i) for i in days]),
                   np.concatenate(days), np.vstack(matrices), np.concatenate(levels))


def partitions(titles):
    rows = evaluate.read_csv(DATA / "article_split.csv")
    split = {r["article"]: r["split"] for r in rows}
    if (len(split) != len(rows) or set(split) != set(titles)
            or any(split[t] != get_split(t) for t in titles)):
        raise ValueError("Missing, duplicated or inconsistent split. Check article_split.csv.")
    events = evaluate.event_dates(evaluate.read_csv(DATA / "event_page_labels.csv"), True)
    category = {r["article"]: r["category"] for r in archive.catalog() if r["cohort"] == "event"}
    if set(events) != set(category):
        raise ValueError("Event pages and labels disagree.")
    groups = {name: {} for name in ("train", "validation", "test")}
    for page, title in enumerate(titles):
        if title in events:
            groups[split[title]][page] = events[title]
    return groups, category


def targets(data, pages):
    selected = np.zeros(len(data.X), dtype=bool)
    target = np.zeros(len(data.X), dtype=np.uint8)
    for page, dates in pages.items():
        sl = data.rows(page)
        selected[sl] = True
        for day in dates:
            target[sl] |= np.abs(data.day[sl] - (day - archive.START).days) <= WINDOW
    return selected, target[selected]


def selected_peaks(data, pages, scores, gap, threshold):
    for page in pages:
        start, end = data.offsets[page:page + 2]
        candidates = np.flatnonzero(scores[start:end] >= threshold) + start
        if len(candidates):
            kept = pm.suppress(data.day[candidates], scores[candidates], gap)
            for j in candidates[kept]:
                yield page, j


def choose_rule(data, validation, scores):
    """Sweep on validation only, tracking unique covered article-days."""
    total = sum(len(dates) for dates in validation.values())
    candidates = []
    for gap in (0, 2, 4, 7):
        found = list(selected_peaks(data, validation, scores, gap, 0.05))
        found.sort(key=lambda pair: -scores[pair[1]])
        pos = hits = 0
        covered = set()
        for step in range(80, 4, -1):
            threshold = step / 100
            while pos < len(found) and scores[found[pos][1]] >= threshold:
                page, j = found[pos]
                peak = archive.DATES[data.day[j]]
                match = {d for d in validation[page] if abs((peak - d).days) <= WINDOW}
                hits += bool(match)
                covered.update((page, d) for d in match)
                pos += 1
            precision, recall = hits / max(1, pos), len(covered) / total
            f1 = 2 * precision * recall / max(1e-12, precision + recall)
            candidates.append((f1, precision, gap, threshold))
    _, _, gap, threshold = max(candidates)
    return {"gap": gap, "threshold": threshold}


def as_spikes(data, pages, scores, rule):
    spikes = []
    for page, j in selected_peaks(data, pages, scores, **rule):
        day = archive.DATES[data.day[j]].isoformat()
        spikes.append({"article": data.titles[page], "start_date": day, "end_date": day, "peak_date": day})
    return spikes


def evaluate_group(data, pages, spikes):
    labels = {data.titles[i]: days for i, days in pages.items()}
    return evaluate.score_method(spikes, labels, WINDOW)


def export_trees(estimator, rule, features=pm.FEATURES):
    # Read sklearn's numeric node representation only at training time. Validate
    # the standalone evaluator before replacing any finished artifact.
    trees = []
    for (predictor,) in estimator._predictors:
        tree = []
        for node in predictor.nodes:
            if node["is_leaf"]:
                tree.append([float(node["value"])])
            else:
                tree.append([int(node["feature_idx"]), float(node["num_threshold"]),
                             int(node["left"]), int(node["right"])])
        trees.append(tree)
    return {"version": pm.VERSION, "features": features[:estimator.n_features_in_], **rule,
            "intercept": float(estimator._baseline_prediction.ravel()[0]), "trees": trees}


def bootstrap(data, pages, spikes):
    """Resample entire test articles so repeated events on one page stay together."""
    counts = np.zeros((len(pages), 4), dtype=np.int64)
    grouped = {}
    for spike in spikes:
        grouped.setdefault(spike["article"], []).append(spike)
    for row, (i, days) in enumerate(pages.items()):
        title = data.titles[i]
        result = evaluate.score_method(grouped.get(title, []), {title: days}, WINDOW)
        counts[row] = [result[key] for key in ("true_positive_spikes", "spikes", "covered_events", "labeled_events")]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(1000):
        tp, n, covered, total = counts[rng.integers(len(pages), size=len(pages))].sum(axis=0)
        p, r = tp / max(1, n), covered / max(1, total)
        draws.append([p, r, 2 * p * r / max(1e-12, p + r)])
    bounds = np.percentile(draws, [2.5, 97.5], axis=0)
    return dict(zip(("precision", "recall", "f1"), bounds.T.round(4).tolist()))


def write_index(output, data, series, scores, rule):
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["article", "date", "views", "baseline", "score"])
        for page, j in selected_peaks(data, range(len(data.titles)), scores, **rule):
            day = data.day[j]
            name = data.titles[page]
            level = data.baseline[j]
            writer.writerow([name, archive.DATES[day], int(series[name][day]),
                             round(level, 3) if np.isfinite(level) else "", round(scores[j], 5)])


def fit(data, series):
    groups, category = partitions(data.titles)
    train, validation, test = (groups[k] for k in ("train", "validation", "test"))
    mask, target = targets(data, train)
    report = {
        "scope": "Retrospective event pages. Training uses views alone. Validation chooses F1 cutoff and spacing.",
        "match_window_days": WINDOW,
        "splits": {name: {"articles": len(g), "events": sum(map(len, g.values())),
                          "missing_views": sum(not np.any(series[data.titles[i]] >= 0) for i in g)}
                   for name, g in groups.items()},
        "fit_candidates": len(target), "fit_positive": int(target.sum()),
        "rules": {}, "validation_event_pages": {}, "test_event_pages": {},
    }
    print(report, flush=True)
    models = {}
    sample = np.random.default_rng(SEED).choice(len(mask), min(len(mask), 2000), replace=False)
    for method, width in [(pm.LOCAL, pm.LOCAL_COUNT), (pm.METHOD, len(pm.FEATURES))]:
        print("Training", method, flush=True)
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.075, max_iter=140, max_leaf_nodes=15,
            l2_regularization=2, min_samples_leaf=55, early_stopping=False, random_state=SEED,
        )
        estimator.fit(data.X[mask, :width], target)
        vmask = np.zeros(len(mask), dtype=bool)
        for page in validation:
            vmask[data.rows(page)] = True
        scores = np.zeros(len(mask))
        scores[vmask] = estimator.predict_proba(data.X[vmask, :width])[:, 1]
        rule = choose_rule(data, validation, scores)
        report["rules"][method] = rule
        val = as_spikes(data, validation, scores, rule)
        result = evaluate_group(data, validation, val)
        report["validation_event_pages"][method] = result
        print("Validation", method, rule, result, flush=True)
        # Only now, after the rule is frozen, apply it to the remaining articles.
        scores[~vmask] = estimator.predict_proba(data.X[~vmask, :width])[:, 1]
        spikes = as_spikes(data, test, scores, rule)
        report["test_event_pages"][method] = evaluate_group(data, test, spikes)
        print("Test", method, report["test_event_pages"][method], flush=True)
        model = export_trees(estimator, rule)
        np.testing.assert_allclose(pm.predict(model, data.X[sample]), scores[sample], atol=1e-10)
        models[pm.PATHS[method]] = model

    report["test_article_bootstrap_95"] = bootstrap(data, test, spikes)
    report["by_category"] = {}
    for name in sorted(set(category.values())):
        subset = {i: days for i, days in test.items() if category[data.titles[i]] == name}
        if subset:
            results = [s for s in spikes if category[s["article"]] == name]
            report["by_category"][name] = evaluate_group(data, subset, results)
    with tempfile.TemporaryDirectory(dir=RESULTS) as folder:
        def stage(path):
            return Path(folder) / path.name
        for path, model in models.items():
            stage(path).write_text(json.dumps(model, allow_nan=False) + "\n", encoding="utf-8")
        stage(pm.METRICS_PATH).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        write_index(stage(FEED), data, series, scores, rule)
        for path in (FEED, *models, pm.METRICS_PATH):
            stage(path).replace(path)


if __name__ == "__main__":
    views = archive.load_archive()
    with threadpool_limits(limits=4):
        fit(samples(views), views)
