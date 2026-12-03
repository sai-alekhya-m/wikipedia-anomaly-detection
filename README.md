# Detecting and Explaining Attention Spikes in Wikipedia Page Views

CSE 881 project. The detector flags unusual daily page views and checks which spikes line up with a Wikipedia Current Events entry.

## What is implemented

- `src/select_articles.py` chooses 2,000 articles, 500 from each of politics, sports, science, and disasters.
- `src/collect_current_events.py` downloads the Current Events portal.
- `src/preprocess_current_events.py` resolves redirects and links portal bullets to the study articles.
- `src/labels.py` separates specific event articles from broad topic pages such as Earthquake. The main score uses specific articles only. Broad pages contribute burst candidates, which stay out of that score until they are checked by hand.
- `src/collect_pageviews.py` downloads daily views for 2023–2025. A second run resumes. Titles that return HTTP 404 are listed in `data/raw/pageviews_missing.csv` and are not stored as zero.
- `src/preprocess_pageviews.py` checks dates, counts, and duplicates, writes gap and invalid reports, and saves `data/processed/pageviews_clean.csv.gz`.
- `src/detector.py` is our detector. It scores `log1p(views)` against the same-weekday median of the previous eight weeks, then a robust z-score. A day is flagged only when that score clears the threshold and views are at least 1.5 times the seasonal level. The threshold is the one with the best F1 on the sweep 2.5, 3.0, 3.5, 4.0, 4.5. The raw-count score is kept as `raw_seasonal`.
- `src/baselines.py` runs the three library baselines from the proposal: a 30-day rolling z-score, Isolation Forest, and STL residuals. Isolation Forest only flags days above the article median. STL fills gaps of up to three days.
- `src/evaluate.py` reports spike precision and event recall separately, then their harmonic mean. It also reports a strong-label slice, category breakdowns, and case studies.
- `src/prototype.py` serves the interactive page in `web/`.

## Run

From the repository root:

```bash
python src/run_all.py
```

That rebuilds the labels, checks the detector on a planted spike, downloads page views if `data/processed/pageviews_clean.csv.gz` is missing, then scores every article and writes `results/metrics.json`.

```bash
python src/prototype.py
```

Then go to `http://127.0.0.1:8765`. Search an article, or open one of the pinned events. The method control reruns that series with the log detector, the raw-count ablation, and the three baselines. An article that is not in the local file is fetched from the Wikimedia pageviews API.

`results/hand_review_sample.csv` still has a blank `verified` column. Mark a row `yes` or `no` only after reading it.

Isolation Forest needs `scikit-learn`. STL needs `statsmodels`. If either is missing, that baseline is skipped and the other methods still run.
