#!/usr/bin/env python3
"""Person 2: explain event matching errors using already-generated spikes."""
import argparse
import json
from collections import defaultdict
from datetime import timedelta
import detector as d
import evaluate as e
import person2_v2 as p

WINDOW = 2
LIMIT = 15


def analyse(titles, labels, series, spikes, threshold):
    events = {a: days for a, days in labels['specific'].items() if a in titles}
    text_rows = [r for r in labels['candidates'] if r['use_in_main_score'] == '1']
    texts = e.event_text(text_rows)
    by_article = defaultdict(list)
    for s in spikes:
        if s['article'] in events and s['method'] == d.METHOD_LOG:
            by_article[s['article']].append(s)
    classes = ('hit', 'missed_new_page', 'missed_with_history')
    counts = dict.fromkeys(classes, 0)
    examples = {k: [] for k in (*classes, 'false_alarm')}
    spike_counts = {'hit': 0, 'false_alarm': 0, 'early_page': 0}
    missing_views = 0
    def add(kind, row):
        if len(examples[kind]) < LIMIT:
            examples[kind].append(row)
    def record(a, day, s=None):
        return {'article': a, 'date': day.isoformat(),
                'score': float(s['score']) if s and s.get('score') not in (None, '') else None,
                'peak_fold': float(s['peak_fold']) if s and s.get('peak_fold') not in (None, '') else None,
                'portal_text': texts.get((a, day.isoformat()), ''),
                'peak_date': s.get('peak_date') if s else None,
                'baseline_kind': s.get('baseline_kind') if s else None}
    for a, days in sorted(events.items()):
        points = series.get(a, [])
        first = min((day for day, _, observed in points if observed), default=None)
        for day in sorted(days):
            matching = [s for s in by_article[a] if e.matched(s, {day}, WINDOW)]
            best = max(matching, key=lambda s: float(s['score'])) if matching else None
            age = (day - first).days if first is not None else None
            if best:
                kind = 'hit'
            elif age is None or age < 28:
                kind = 'missed_new_page'
            else:
                kind = 'missed_with_history'
            if first is None and not best:
                missing_views += 1
            counts[kind] += 1
            row = record(a, day, best)
            row.update(first_observed_day=first.isoformat() if first else None,
                       history_age_days=age, missing_pageviews=first is None)
            add(kind, row)
        for s in sorted(by_article[a], key=lambda s: s['peak_date']):
            hits = e.covered_days(s, days, WINDOW)
            kind = 'hit' if hits else 'false_alarm'
            spike_counts[kind] += 1
            spike_counts['early_page'] += s.get('baseline_kind') == 'early_page'
            if not hits:
                add('false_alarm', record(a, e.parse_day(s['peak_date']), s))
    # For missed examples report the actual daily diagnostic, if scored.
    # No new spike detection or threshold selection enters the counts.
    cached = {}
    for kind in ('missed_new_page', 'missed_with_history'):
        for row in examples[kind]:
            a = row['article']
            if a not in cached:
                cached[a] = {r['date']: r for r in d.score_series(series.get(a, []), threshold, 'log')}
            r = cached[a].get(e.parse_day(row['date']))
            if r is not None:
                row['score'] = round(r['score'], 4)
                row['event_day_fold'] = round(r['fold'], 4) if __import__('math').isfinite(r['fold']) else None
                row['baseline_kind'] = r.get('baseline_kind')
            # No matched peak exists, so peak_fold remains null.
    return {'event_counts': counts, 'spike_counts': spike_counts,
            'missing_pageview_events': missing_views, 'examples': examples,
            'example_limit': LIMIT}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', action='store_true')
    args = parser.parse_args()
    tag = 'development' if args.development else 'v2'
    pageviews, _, _, labels, event, _, _, test = p.load_inputs(args.development)
    path = p.DATA / f'spikes_{tag}.csv'
    if not path.is_file():
        raise SystemExit(f'Missing {path}; run person2_v2.py --stage all first.')
    metrics_path = p.RESULTS / f'metrics_{tag}.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    if metrics['mode'] != tag:
        raise SystemExit('Metrics mode mismatch')
    spikes = e.read_csv(path)
    series = d.load_pageviews(pageviews)
    report = {'mode': tag, 'match_window_days': WINDOW,
              'chosen_threshold': metrics['chosen_threshold'],
              'notes': ['Event dates deduplicated by article/date. Hit uses the same expanded spike interval as evaluate.py.',
                        'Missed events with first observation at least 28 days earlier are missed_with_history; all other misses (including missing pageviews) are missed_new_page. Missing pageviews are separately counted; first observation is not a creation date.',
                        'False alarms mean unmatched portal labels, not verified false positives.',
                        'For missed examples, score and event_day_fold describe the event day if scored; peak_fold is null because no matched spike exists.',
                        'Examples are deterministic and capped at 15 per class, or fewer if the class is smaller.']}
    for key, titles in [('development_all_event_pages', event), ('test_event_pages', event & test)]:
        block = analyse(titles, labels, series, spikes, metrics['chosen_threshold'])
        c, s = block['event_counts'], block['spike_counts']
        m = metrics[key][d.METHOD_LOG]
        if (c['hit'] != m['covered_events'] or c['missed_new_page'] + c['missed_with_history'] != m['missed_events'] or s['hit'] != m['true_positive_spikes'] or s['false_alarm'] != m['false_positive_spikes']):
            raise SystemExit(f'Error counts disagree with {metrics_path.name}: {key}')
        report[key] = block
        print(key, c, s, flush=True)
    out = p.RESULTS / ('error_analysis_development.json' if args.development else 'error_analysis.json')
    p.write_json(out, report)
    print(f'Wrote {out}', flush=True)


if __name__ == '__main__':
    main()
