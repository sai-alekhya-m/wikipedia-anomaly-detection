#!/usr/bin/env python3
"""Person 2: separate development and final event-cohort experiments.

The legacy detector/evaluate commands remain unchanged. This driver never
writes their legacy spikes or metrics. The final mode requires v2 inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import detector as d
import evaluate as e

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'processed'
RAW = ROOT / 'data' / 'raw'
RESULTS = ROOT / 'results'
METHODS = (d.METHOD_LOG, d.METHOD_RAW, 'rolling_z', 'stl', 'isolation_forest')


def required_csv(path):
    if not path.is_file():
        raise SystemExit(f'Missing required file: {path}')
    rows = e.read_csv(path)
    if not rows:
        raise SystemExit(f'No records in {path}')
    return rows


def load_inputs(development):
    if development:
        pageviews = DATA / 'pageviews_clean.csv.gz'
        articles = RAW / 'articles.csv'
        labels_path = DATA / 'label_candidates.csv'
        labels = e.prepare_labels()
        article_rows = required_csv(articles)
        all_titles = {row['article'] for row in article_rows}
        event = set(labels['specific']) & all_titles
        control = all_titles - event
        # Temporary split, never written to article_split.csv (Person 3 owns it).
        split = {a: ('test' if int(hashlib.sha256(a.encode('utf-8')).hexdigest()[:8], 16) % 5 == 0 else 'train') for a in all_titles}
    else:
        pageviews = DATA / 'pageviews_v2.csv.gz'
        articles = RAW / 'articles_v2.csv'
        labels_path = DATA / 'event_page_labels.csv'
        article_rows = required_csv(articles)
        all_titles = {row['article'] for row in article_rows}
        event = {r['article'] for r in article_rows if r['cohort'] == 'event'}
        control = {r['article'] for r in article_rows if r['cohort'] == 'control'}
        if event & control or event | control != all_titles:
            raise SystemExit('Invalid event/control cohort assignment')
        split_rows = required_csv(DATA / 'article_split.csv')
        split = {r['article']: r['split'] for r in split_rows}
        if len(split) != len(split_rows):
            raise SystemExit('Duplicate articles in article_split.csv')
        if all_titles - set(split) or any(split[a] not in ('train', 'test', 'validation', 'val') for a in all_titles):
            raise SystemExit('Split must cover every v2 article with valid split names')
        labels = e.prepare_labels(labels_path, articles)
        if set(labels['specific']) != event:
            raise SystemExit('Event labels and event cohort do not agree; check Person 1 files')
    if not pageviews.is_file():
        raise SystemExit(f'Missing required file: {pageviews}')
    train = {a for a in all_titles if split[a] != 'test'}
    test = all_titles - train
    if not event & train or not event & test:
        raise SystemExit('Both non-test and test event cohorts must be nonempty')
    return pageviews, articles, labels_path, labels, event, control, train, test


def score_subset(spikes, labels, titles):
    events = {a: days for a, days in labels['specific'].items() if a in titles}
    return e.score_method([s for s in spikes if s['article'] in titles], events, window=2)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sweep(series, labels, event, control, train, test):
    # Compute threshold metrics on non-test events only, then freeze threshold.
    by_threshold = {t: [] for t in d.THRESHOLDS}
    dev_events = event & train
    if dev_events & test:
        raise SystemExit("Threshold sweep includes test articles.")
    dev_with_views = sorted(dev_events & set(series))
    for index, a in enumerate(dev_with_views, 1):
        scored = d.score_series(series[a], threshold=d.THRESHOLDS[0], transform='log')
        for t in d.THRESHOLDS:
            d.apply_threshold(scored, t, 'log')
            by_threshold[t].extend(d.merge_spikes(a, scored, d.METHOD_LOG))
        if index % 2000 == 0 or index == len(dev_with_views):
            print(f'sweep {index}/{len(dev_with_views)}', flush=True)
    ranked = [(t, score_subset(by_threshold[t], labels, dev_events)) for t in d.THRESHOLDS]
    chosen = d.choose_threshold(ranked)
    for t, m in ranked:
        print(f"threshold {t:.1f}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}", flush=True)
    # The control rate uses only observed, non-test controls; no control label
    # assumptions enter threshold selection. Missing articles are counted separately.
    dev_control = control & train
    observed_control = dev_control & set(series)
    control_count = sum(len(d.merge_spikes(a, d.score_series(series[a], chosen, 'log'), d.METHOD_LOG)) for a in sorted(observed_control))
    return chosen, {
        'chosen_threshold': chosen,
        'rule': 'Maximum F1 on non-test event articles only; ties closest to 3.5',
        'match_window_days': 2,
        'thresholds': {f'{t:.1f}': {'overall': m} for t, m in ranked},
        'non_test_event_articles': len(dev_events),
        'non_test_event_articles_with_views': len(dev_events & set(series)),
        'control_spikes_per_article': control_count / len(observed_control) if observed_control else None,
        'control_spikes': control_count,
        'control_articles_observed': len(observed_control),
        'control_articles_missing': len(dev_control - set(series)),
        'control_rate_scope': 'observed non-test controls only',
        'threshold_fit_excludes_test': True,
        'label_meaning': (
            'Portal links are event-associated labels, not verified anomaly ground truth. '
            'A linked article-date can have no unusual traffic spike.'
        ),
    }


def append_spikes(path, spikes, write_header):
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=d.SPIKE_FIELDS, extrasaction='ignore')
        if write_header:
            writer.writeheader()
        writer.writerows(spikes)


def score_detectors(series, chosen, path):
    """Score log and raw detectors, checkpointing so a crash can resume."""
    progress = path.with_suffix('.progress')
    if path.is_file() and not progress.is_file() and path.stat().st_size > 200:
        print(f'detector spikes already complete: {path}', flush=True)
        return
    done = set()
    if path.is_file() and progress.is_file():
        done = {line for line in progress.read_text(encoding='utf-8').splitlines() if line}
        print(f'resuming detector from {len(done)} articles', flush=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            path.unlink()
        progress.write_text('', encoding='utf-8')
    remaining = [(article, points) for article, points in sorted(series.items()) if article not in done]
    batch = []
    names = []
    write_header = not path.is_file() or path.stat().st_size == 0
    for index, (article, points) in enumerate(remaining, 1):
        batch.extend(d.merge_spikes(article, d.score_series(points, chosen, 'log'), d.METHOD_LOG))
        batch.extend(d.merge_spikes(article, d.score_series(points, d.THRESHOLD, 'raw'), d.METHOD_RAW))
        names.append(article)
        if len(names) >= 500 or index == len(remaining):
            append_spikes(path, batch, write_header)
            write_header = False
            with progress.open('a', encoding='utf-8') as handle:
                handle.write(''.join(name + '\n' for name in names))
            print(f'detector {len(done) + index}/{len(series)}', flush=True)
            batch.clear()
            names.clear()
    progress.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development', action='store_true', help='Smoke/development run on original data; not final v2 metrics')
    p.add_argument('--stage', choices=('sweep', 'score', 'all'), default='sweep')
    args = p.parse_args()
    tag = 'development' if args.development else 'v2'
    pageviews, articles, labels_path, labels, event, control, train, test = load_inputs(args.development)
    if args.development:
        print('DEVELOPMENT ONLY: original specific-label articles are a proxy event cohort; other articles are proxy controls.', flush=True)
    series = d.load_pageviews(pageviews)
    if set(series) - (event | control):
        raise SystemExit('Unexpected page-view titles outside article list')
    print(f'Loaded {len(series)} observed articles. Non-test event pages: {len(event & train)}; held-out event pages: {len(event & test)}', flush=True)
    sweep_path = RESULTS / f'threshold_sweep_{tag}.json'
    if args.stage == 'score':
        if not sweep_path.is_file():
            raise SystemExit(f'Missing {sweep_path}; run --stage sweep first.')
        report = json.loads(sweep_path.read_text(encoding='utf-8'))
        if not report.get('threshold_fit_excludes_test'):
            raise SystemExit('Refusing to score: the saved sweep did not exclude test articles.')
        chosen = float(report['chosen_threshold'])
        print(f'Using frozen threshold {chosen} from {sweep_path}', flush=True)
    else:
        chosen, report = sweep(series, labels, event, control, train, test)
        report.update({'mode': tag, 'pageviews': str(pageviews.relative_to(ROOT)), 'labels': str(labels_path.relative_to(ROOT)), 'articles': str(articles.relative_to(ROOT))})
        write_json(sweep_path, report)
        print(f'Frozen threshold: {chosen}; wrote {sweep_path}', flush=True)
    if args.stage == 'sweep':
        return

    # Only now apply the selected threshold to all observed articles.
    import baselines as b
    import sklearn  # fail loudly rather than silently omit a required method
    import statsmodels
    spikes_path = DATA / f'spikes_{tag}.csv'
    score_detectors(series, chosen, spikes_path)
    detector_spikes = e.read_csv(spikes_path)
    baseline_path = DATA / f'baseline_spikes_{tag}.csv'
    if baseline_path.is_file() and baseline_path.stat().st_size > 200:
        print(f'baseline spikes already complete: {baseline_path}', flush=True)
        baseline_spikes = e.read_csv(baseline_path)
    else:
        baseline_spikes = b.library_spikes(series, fit_articles=train)
        d.write_spikes(baseline_path, baseline_spikes)
    all_spikes = detector_spikes + baseline_spikes
    results = {
        'mode': tag, 'chosen_threshold': chosen, 'match_window_days': 2,
        'evaluation_note': 'Portal-linked event matching is a weak label proxy, not verified anomaly truth. Missing page-view articles remain in recall denominator.',
        'baseline_note': 'Raw threshold fixed at 3.5. Isolation Forest is fit on a 300,000-row sample of non-test articles only; the cutoff is frozen before test rows are scored. STL and per-article median use complete article histories (retrospective detection).',
        'development_all_event_pages_note': 'Descriptive only, includes held-out articles; do not use for tuning.',
        'event_articles': len(event), 'test_event_articles': len(event & test),
        'test_event_articles_missing_views': len((event & test) - set(series)),
        'development_all_event_pages': {}, 'test_event_pages': {},
    }
    for method in METHODS:
        rows = [r for r in all_spikes if r['method'] == method]
        results['development_all_event_pages'][method] = score_subset(rows, labels, event)
        m = score_subset(rows, labels, event & test)
        results['test_event_pages'][method] = m
        print(f"{method}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}", flush=True)
    write_json(RESULTS / f'metrics_{tag}.json', results)
    print(f'Wrote metrics_{tag}.json', flush=True)


if __name__ == '__main__':
    main()
