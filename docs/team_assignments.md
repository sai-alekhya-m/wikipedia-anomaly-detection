# Work split for the next pass

The project is an attention monitor. A Wikipedia page’s daily views show what people suddenly started reading. The Current Events portal is the check on whether that attention matches a reported event. The grade depends on a method we wrote ourselves, a comparison against the baselines already in the repo, and the website at `http://127.0.0.1:8765`.

Today the log detector is the best method. On the current 1,931 articles its F1 is 0.099 at threshold 4.5 (precision 0.068, recall 0.180). That number is the one to beat on a fair test split. Read `results/metrics.json` before changing anything.

Do this work in the order below. Person 3 can train on the current file while Person 1 is downloading. Person 2 can code the cold-start rule on the current file at the same time. The final table waits until Person 1’s new file exists.

## Rules for all three

Work from the repository root, `/Users/anasshabaan/Desktop/wikipedia-anomaly-detection`.

Run Python as `python3 src/<script>.py` from that directory.

Do not overwrite these files. The current demo and the current numbers depend on them.

- `data/raw/articles.csv` (the original 2,000 pages)
- `data/raw/pageviews.jsonl` (the download that can be resumed)
- `data/processed/pageviews_clean.csv.gz` (1,931 articles, 1,903,236 rows)
- `results/metrics.json`

New results go to new filenames (`articles_v2.csv`, `pageviews_v2.csv.gz`, `metrics_v2.json`). After a new file is checked, the website can be pointed at it.

A 404 from the pageviews API is a missing article. Write it to a missing-articles CSV. Do not store it as zero views.

Pageview series are a CSV with columns `article,date,views`. The kept copy is gzip (`pageviews_clean.csv.gz`, `pageviews_v2.csv.gz`). `pageviews.jsonl` is only the resume log for the download. Every script reads series through `detector.load_pageviews`, which accepts either the gzip or a plain CSV. Do not write a second parser that assumes one of those two.

A portal link is an event-associated label, not proof that views spiked. Thresholds and the final F1 use those labels as the event check. `results/label_inspection.json` is a hand review of a sample, used to say how often a linked day actually looks like a traffic spike.

The presentation is Dec 8 or Dec 10. The report is Dec 13. The final comparison table needs to exist before the slides.

## Person 1 — build the event-page corpus

You own the article list and the download. Person 2 and Person 3 cannot produce the final numbers until your gzip exists.

### Why this list, and not a random crawl

`data/processed/event_article_links.csv` has 64,842 linked titles. 25,558 of them appear in 2023–2025, and about 2,616 of those have a year in the title and are not in the current 2,000. Those are event pages (`2024 Mangaf building fire`, not `Earthquake`). Pages such as United States, Israel, Russia, and Gaza war are linked thousands of times because the portal mentions them constantly. Leave them out of the main set.

### Step 1. Write `src/build_event_articles.py`

Read `data/processed/event_article_links.csv`. The columns are:

`date, item_index, article, link_role, resolved, in_study_set, study_article, study_category`

Keep a row when all of these are true:

- `resolved` is `1`
- `date` is from `2023-01-01` through `2025-12-31`
- `article` matches the regex `(19|20)\d{2}`
- `article` is not empty

That regex is the same one in `src/labels.py` (`YEAR_IN_TITLE`).

For each kept article, keep one label row per distinct date. If several rows share the same article and date, prefer a row with `link_role` of `context` whose `text` you will join in the next paragraph. Store `link_role` on the label row.

Join the portal sentence from `data/processed/current_events.csv` using `date` and `item_index`. Use the `text` and `section` columns. If the context row’s text is only the article title, keep the longest text you found for that article-date.

Write two files.

`data/raw/articles_v2.csv` with columns:

`article,cohort,category,source`

- One row per article in the original `data/raw/articles.csv`, with `cohort` set to `control`, `category` copied from that file, and `source` set to `original_sample`.
- One row per year-titled event article, with `cohort` set to `event`, `category` set to the portal `section` you saw most often for that article (or `event` if you could not join a section), and `source` set to `current_events`.
- If a title is in both lists, keep a single row with `cohort` set to `event`. The event label is the one the main score uses.

`data/processed/event_page_labels.csv` with columns:

`date,article,category,role,use_in_main_score,link_role,section,text`

Set `role` to `specific` and `use_in_main_score` to `1` for every row. These are the positive dates for the event cohort.

Print these counts before you download anything, and paste them in the group chat:

- control articles
- event articles
- event articles that were already in the original 2,000
- label rows
- distinct label dates

Stop and ask the group if the event-article count is under 1,500 or over 6,000. The expected count is near 2,600 new titles plus the year-titled pages already in the 2,000.

### Step 2. Point the downloader at the new list without touching the old download

`src/collect_pageviews.py` always reads `data/raw/articles.csv` and appends to `data/raw/pageviews.jsonl`. Add optional arguments and keep those paths as the defaults:

- `--articles`, default `data/raw/articles.csv`
- `--jsonl`, default `data/raw/pageviews.jsonl`
- `--missing`, default `data/raw/pageviews_missing.csv`

Use the same resume rule that is already there: a title already stored with status `ok` or `missing` is not requested again. Run the new list against the **same** jsonl. The 1,931 articles already downloaded will be skipped.

```bash
python3 src/collect_pageviews.py \
  --articles data/raw/articles_v2.csv \
  --jsonl data/raw/pageviews.jsonl \
  --missing data/raw/pageviews_missing_v2.csv
```

If the script exits with status 1, it printed the titles that still failed. Run the same command again. Failures from the last run were HTTP 429, and a second run cleared them. Do not delete the jsonl.

Give the script a descriptive User-Agent. The file already has one. Leave it.

### Step 3. Preprocess into a new gzip

`src/preprocess_pageviews.py` also has hardcoded paths. Add the same kind of arguments:

- `--articles`, default `data/raw/articles.csv`
- `--jsonl`, default `data/raw/pageviews.jsonl`
- `--output`, default `data/processed/pageviews_clean.csv.gz`
- `--summary`, default `data/processed/pageviews_preprocessing_summary.json`

Run:

```bash
python3 src/preprocess_pageviews.py \
  --articles data/raw/articles_v2.csv \
  --jsonl data/raw/pageviews.jsonl \
  --output data/processed/pageviews_v2.csv.gz \
  --summary data/processed/pageviews_v2_summary.json
```

The output columns stay `article,date,views`. Do not fill missing days with zeros. A page created in 2024 will have a long gap at the start of 2023. That gap is real.

### Step 4. Hand off

Send the group these paths and the summary counts (`articles_requested`, `articles_collected`, `articles_missing`, `rows`):

- `data/raw/articles_v2.csv`
- `data/processed/event_page_labels.csv`
- `data/processed/pageviews_v2.csv.gz`
- `data/processed/pageviews_v2_summary.json`

You are done when the gzip loads with `detector.load_pageviews`, the article count matches the summary, and a spot check of `2024 Mangaf building fire` still returns rows.

## Person 2 — fix the detector and rebuild the comparison

You own `src/detector.py`, the baseline rerun, and the written error analysis. Do not replace the seasonal-median method with a library. Person 3’s network is a separate method.

### Step 1. Cold start

`score_series` in `src/detector.py` refuses a day until that weekday has 4 earlier observations (`MIN_HISTORY = 4`, `LOOKBACK_WEEKS = 8`). A page created on the day of the event never gets flagged on that day. `2024 Mangaf building fire` is the example: the fire is 2024-06-12, and the only current spike is 2025-06-12.

Add a second baseline, used only when the same-weekday history has fewer than 4 days:

- If at least 7 earlier observed days exist, the seasonal level is the median of `log1p(views)` on those days, ignoring weekday. Apply the same robust z-score and the same 1.5× gate.
- If fewer than 7 earlier days exist, do not flag that day.

Mark which rule fired. On each scored row add `baseline_kind` of `same_weekday` or `early_page`. On each spike, copy the peak day’s `baseline_kind` into the spike record and through `write_spikes`. Add the column to `SPIKE_FIELDS`.

Keep the weekend self-test passing: `python3 src/detector.py --self-test`. Add one more check in `self_test`: a series that is 20 views for 30 days and 800 views on day 31 is flagged, and a series that is 100 views every day is not flagged. The planted 2,500-view spike on the weekend series must still be the only flag in that series.

### Step 2. One threshold for event pages, a rate for ordinary pages

The current sweep lives in `detector.py` (`THRESHOLDS = (2.5, 3.0, 3.5, 4.0, 4.5)`). Keep that sweep. Run it on event-cohort articles only when choosing the threshold. Ordinary control pages do not have reliable positive dates, so they do not vote on the threshold.

Read `data/raw/articles_v2.csv` for the cohort. Until that file exists, test your code on `data/processed/pageviews_clean.csv.gz` and treat every current article as one cohort.

Write `results/threshold_sweep_v2.json` with:

- `chosen_threshold`, chosen by highest F1 on event-page labels, window of 2 days, tie broken by closeness to 3.5
- the full sweep
- `control_spikes_per_article` at that same threshold (spike count divided by control article count). This is a rate, not an F1.

### Step 3. Score the new labels

`src/evaluate.py` reads `data/processed/label_candidates.csv`, which only covers the original portal hits. Add an optional labels path. For the v2 run, pass `data/processed/event_page_labels.csv`.

Write `results/metrics_v2.json`, not `results/metrics.json`. Include the log detector, `raw_seasonal`, `rolling_z`, `stl`, and `isolation_forest`.

Run the baselines on the new gzip explicitly so they do not reopen the old file:

```bash
python3 src/baselines.py --pageviews data/processed/pageviews_v2.csv.gz
```

`baselines.py` writes `data/processed/baseline_spikes.csv`. Copy that file to `data/processed/baseline_spikes_v2.csv` before you evaluate, or add an `--output` argument and use it. Do not leave Person 3 reading a half-written file.

Use the split file Person 3 creates, `data/processed/article_split.csv`. The F1 you report as the final number is computed on `split == test` only. Also report the event-cohort F1 on all event articles as a development number, and label it that way in the JSON (`development_all_event_pages` and `test_event_pages`).

### Step 4. Write `src/error_analysis.py`

Read the v2 spikes for `method == seasonal_median`, the event labels, and the pageview series. For every event-page label date, classify it as one of:

- `hit`: some spike on that article overlaps the date by 2 days
- `missed_new_page`: no hit, and the article’s first observed day is fewer than 28 days before the event
- `missed_with_history`: no hit, and the article had more than 28 days of history before the event

For every spike on an event article, classify it as `hit` or `false_alarm` using the same 2-day window.

Write `results/error_analysis.json` with the counts and 15 examples of each class. Each example needs `article`, `date`, `score`, `peak_fold`, and the portal `text` when one exists. Also count how many spikes used `baseline_kind == early_page`.

This file is what the presentation uses to explain the remaining errors. A single F1 with no breakdown is not enough.

### Step 5. You are done when

- `python3 src/detector.py --self-test` passes, including the new early-page check
- `results/metrics_v2.json` has all five methods on the test event pages
- `results/error_analysis.json` has the three miss/hit classes and 15 examples each
- the log detector’s test F1 is reported next to the other four methods, whether or not it won

## Person 3 — the GPU model and the explanation

You own a PyTorch model that you write, the train/test split, and the explanation list on the website. Using an off-the-shelf anomaly class from a library does not count. A pretrained text encoder is allowed only as a feature extractor for the explanation ranker, and only after the view model is trained.

### Step 1. Check the GPU and pin the split

```bash
python3 -m pip install torch
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

Write `src/make_split.py`. It reads an article list and writes `data/processed/article_split.csv` with columns `article,split`. Hash the title with SHA-256, interpret the first 8 hex digits as an integer, and assign `test` when that integer mod 5 is 0. Otherwise assign `train`. About 20% of articles land in test. Seed nothing else; the hash is the seed. Write this file on day 1 from `data/raw/articles.csv` so you can train immediately, then regenerate it from `data/raw/articles_v2.csv` when Person 1 finishes. Tell Person 2 when you regenerate it. Do not change the hash rule after that.

### Step 2. The network

Create `src/neural_detector.py`. Load series with `detector.load_pageviews`. Build windows with `detector.fill_short_gaps`. Skip a window if any of the 56 input days is missing after that fill.

Each example:

- Input length 56. Each day is 8 numbers: `log1p(views)` and a 7-way weekday one-hot.
- Target: `log1p(views)` on the next day.
- The model is a small 1D convolutional network you define in this file: two conv layers (8 input channels, then 32, then 32), kernel size 3, padding 1, ReLU, dropout 0.1, then a linear layer to one output. Adaptive average pool over time before the linear layer so the output is a single number.
- Loss: `torch.nn.SmoothL1Loss`. Spikes are rare, so this loss learns a normal day instead of memorizing the spikes.
- Optimizer: Adam, learning rate `1e-3`, batch size 256, at most 20 epochs.
- Hold out validation from the training articles only. Test stays `hash % 5 == 0`. Validation is `hash % 10 == 1`. That bucket cannot overlap test, because a multiple of 10 is already a multiple of 5, so `hash % 10 == 0` would have put every validation article into test. Keep validation articles out of the gradient updates. Stop if validation loss does not improve for 3 epochs.
- Fit every threshold on non-test articles only. The neural threshold uses validation event pages only. The reported F1 is computed once on test event pages after the threshold is frozen.
- Save `results/neural.pt` and `results/neural_train.json`. The JSON needs the device name, the epoch you kept, the best validation loss, the article-list path, and the split path.

Train on train articles only. Fit the flagging threshold on validation articles only. Touch the test articles once, after the threshold is frozen.

### Step 3. Turn predictions into spikes

On each scored day:

- `residual = log1p(actual) - predicted`
- robust z-score of that residual against the previous 56 residuals, using the same `0.6745 * residual / MAD` scale as `detector.robust_z`
- if the MAD is about 0, use scale `0.1`
- flag the day when the score is at least the threshold, the residual is positive, and actual views are at least 1.5 times `expm1(predicted)`

Sweep thresholds `2.5, 3.0, 3.5, 4.0, 4.5` on validation event-page labels. Pick the highest F1 at a 2-day window. Write the sweep into `results/neural_train.json`.

Run the frozen model on the test articles. Write spikes to `data/processed/neural_spikes.csv` with the same columns as `detector.SPIKE_FIELDS` and `method` set to `neural`.

Score those spikes with `evaluate.score_method` against `data/processed/event_page_labels.csv`, test articles only. Also score the seasonal-median spikes on those same test articles. Write both blocks to `results/neural_metrics.json` under `neural` and `seasonal_median`.

### Step 4. Explain a spike with a portal sentence

Do this after `results/neural_metrics.json` exists.

For each neural spike on a test article, collect portal rows from `data/processed/current_events.csv` whose date is within 3 days of `peak_date`. Cap the list at 40 sentences. Rank them with a scorer you write:

- Represent the spike as the string `"{article}. Views rose to {peak_fold} times the recent level on {peak_date}."`
- Represent each candidate as its `text`
- Use a frozen pretrained encoder if you want embeddings (`sentence-transformers` is fine here)
- The trainable part is yours: a linear layer on the concatenated embeddings, or a dot product between two linear projections, trained so the true label sentence for that article-date ranks above the other sentences from that week. If a spike has no label sentence, leave it in the output with a blank `matched_label` and still show the top-ranked portal sentence.

Write `results/explanations.csv` with columns:

`article,peak_date,peak_fold,rank,event_date,event_text,score,matched_label`

`matched_label` is `yes` when that sentence’s article and date are in `event_page_labels.csv` for this spike’s article within 2 days.

Report top-1 accuracy: the fraction of test spikes that have a label for which the rank-1 sentence is the matching one. Put that number in `results/neural_metrics.json` under `explanation_top1`.

### Step 5. Show it on the site

`src/prototype.py` serves `web/`. In the `/api/detect` payload, add an `explanations` list for the selected article, read from `results/explanations.csv` when that file exists. In `web/app.js`, under the selected spike, show the top three sentences and whether `matched_label` is `yes`. Keep the existing chart. A missing explanations file leaves the current panel unchanged.

### Step 6. You are done when

- training used the GPU if `torch.cuda.is_available()` is true
- test articles were not used to pick the threshold
- `results/neural_metrics.json` reports neural and seasonal-median F1 on the same test articles
- `results/explanations.csv` has a top sentence for each neural test spike
- the website shows those sentences when you open a test article that has a spike

## What the group turns in together

One table, test event pages only:

| Method | Who | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Seasonal median, log, with the early-page rule | Person 2 |  |  |  |
| Raw-count ablation | Person 2 |  |  |  |
| Rolling z-score | Person 2 |  |  |  |
| STL | Person 2 |  |  |  |
| Isolation Forest | Person 2 |  |  |  |
| Neural next-day model | Person 3 |  |  |  |

Plus Person 2’s three error counts and Person 3’s explanation top-1. Person 1’s article counts go on the data slide: control pages, event pages, rows, and how many titles were missing.

Open the site and walk through one test article where a spike, a portal sentence, and the neural explanation agree. `Indictment and arrest of Julian Assange` around 2024-06-25 is the current example. Pick the new example from `results/error_analysis.json` if that article falls in the training split.
