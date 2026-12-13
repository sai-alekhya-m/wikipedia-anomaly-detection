# WikiPulse

**Which Wikipedia articles drew unusual attention, and what happened around the peak?**

WikiPulse explores daily user pageviews on English Wikipedia from January 2023 through December 2025. It combines a historical spike detector, a searchable archive of 38,270 detected peaks and links to contemporary reporting. You can run the archive, charts, comparisons and evidence search locally without an API key.

[Read the experiment notes](docs/report_notes.md) · [Model results](results/context_metrics.json) · [Evidence audit](results/context_audit.json)

## CSE 881 report and example run

[Final report (PDF)](docs/final-report/CSE881-WikiPulse-Final-Report.pdf) · [Editable ACM source](docs/final-report/main.tex) · [Executed evaluation notebook](notebooks/WikiPulse.ipynb)

To reproduce the reported comparison from saved predictions, install JupyterLab in a Python 3.11 or newer environment and start it from the repository root.

```bash
python -m pip install jupyterlab
python -m jupyter lab notebooks/WikiPulse.ipynb
```

Select **Run → Run All Cells**. Leave `REFIT = False` for the sample run. This mode reads the labels, split assignments and predictions with the Python standard library. It recomputes alert and event counts for the event CNN with its young-page rule, Peak Boost and Context Boost. It also checks every missed test date and compares the same dates shifted by four weeks. The notebook reports the remaining historical baselines from saved counts. No API key or full traffic download is needed for this check.

Expected Balanced output is **7,470 alerts, 3,163 matched alerts, 3,168 covered dates and 0.3921 F1**. To retrain, follow the full experiment instructions below in a separate checkout with Git LFS files present. To rebuild the report, open `docs/final-report/main.tex` with XeLaTeX and BibTeX, or run `tectonic main.tex` inside that directory. Keep the bibliography, plot data and screenshot alongside the source.

## Start the site

Use Python 3.11 or newer and Git LFS. Run these commands from the repository root. If the large data files are already present, skip the LFS commands.

```bash
git lfs install --local
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/prototype.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765). If that port is occupied, use `python src/prototype.py --port 8766` and open [127.0.0.1:8766](http://127.0.0.1:8766). Wait for the server to print the URL. On first launch it indexes 25,762,095 observations in a local, memory-mapped file under `.cache/`. Later launches reuse that index. The trained trees are included. No training or data collection is needed to explore the site.

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. If PyTorch is unavailable on your platform, the three boosted models and the evidence browser only need NumPy and pandas. The app hides unavailable optional detectors.

The Python server binds to the loopback address and is intended for local use. To share an exact view with a teammate, use the link button. The recipient needs a running copy at the same address. Saved spikes stay in the current browser.

## Try an investigation

1. **Explorer** opens Chandrayaan-3. Select the July launch and August landing peaks, or use the previous and next controls. The date label jumps to a year. Drag the overview strip to pan. The chart leaves gaps where views are unavailable. **Compare** overlays a second article on the same dates. Use log scale to examine pages with different traffic levels. Copied links include the detector, sensitivity, dates and comparison.
2. **View evidence** shows the nearby reports, source links and related pages. Compare the detectors on that date. Select a nearby result to inspect that model's chart. **Case notes** downloads measured traffic, dates and source links as Markdown.
3. **Discover** can filter by year, topic, training split and portal match. Try the test set and search for DeepSeek. Switch to **All articles** to inspect quiet pages too. Press `/` from anywhere to search. A title outside the archive is looked up using the Wikimedia pageviews API for the same historical period.
4. **Models** compares held-out results and lets you investigate missed dates and unmatched alerts. Filter misses by reason and try a recovered date in Broad. Use the profile cards to try Focused for fewer alerts, Balanced for the best validation F1 or Broad to recover more dates. The download button above each chart exports every observed day, including warm-up days, for the selected article and method.

## Optional AI explanations

Use **Ask about this spike** to ask a specific question about the change in traffic, source relevance or a comparison. For live answers, set `OPENAI_API_KEY` in the server environment or in a local, ignored `.env` file in the repository root. Never commit a real key.

The browser sends a question only after a visitor chooses a prompt or submits text. For an uncached answer, the server sends OpenAI the question, previous question in this dialog, selected article, peak statistics, related traffic, up to five local excerpts for the selected date and up to two for a different peak on that page. This can incur API charges. The website uses the existing `gpt-4o-mini` client. It checks source IDs, exact quoted passages, selected counts and phrases that overstate causality. Links come from the archive. Click a quote to highlight the matching words. Those checks cannot verify every claim. Review the excerpts.

If there is no relevant excerpt, the app skips generation. When checks fail or the service or key is unavailable, the site shows a labeled archive summary. Custom questions may only receive general context in this case. The server caches validated replies in `.cache/insights/` using a hash of the model, instructions, evidence and question. The browser never receives the key.

## Reproduce the experiments

The article split is fixed in `data/processed/article_split.csv`. The training scripts verify membership against `src/make_split.py`. The first fits Local Boost and Peak Boost. The second fits Context Boost and compares against the frozen Peak Boost index. The audit scripts reproduce the benchmark and classify each missed test date. Run them in order after changing a model. Restart the site after retraining.

```bash
python src/train_peaks.py
python src/train_context.py
python src/audit_peaks.py
python src/audit_misses.py
python -m unittest discover -s tests -v
```

| Detector | Precision | Event recall | F1 |
| --- | ---: | ---: | ---: |
| Context Boost (Balanced) | 42.34% | 36.51% | 0.3921 |
| Peak Boost | 45.44% | 32.50% | 0.3789 |
| Local Boost | 36.94% | 31.34% | 0.3391 |
| Event CNN with debut rule | 30.15% | 32.41% | 0.3124 |
| Event classifier | 29.28% | 23.87% | 0.2630 |
| Weekday median | 9.87% | 43.59% | 0.1610 |

Balanced recovers 348 more labeled dates than Peak Boost at a cost of 941 additional unmatched alerts. Focused gives 61.93% precision at 24.79% recall. Broad reaches 45.76% recall at 28.90% precision.

These are historical results on 4,900 held-out event pages. A portal link within two days is a weak label. It can miss real attention and cannot prove what caused a spike. The models use later observations, so the scores cannot be read as real-time forecasting accuracy.

The optional browser test runs against a local server. It substitutes test responses for AI requests and checks model switching, exports, bookmarks, keyboard navigation, navigation history and responsive layouts.

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/smoke_web.py --port 8765
```

## Code and data

| Path | Purpose |
| --- | --- |
| `src/archive.py` | Validate and index the cleaned archive. The missing sentinel stays distinct from observed zero views. |
| `src/peak_model.py` | Extract candidate peaks, compute features and evaluate the trained JSON trees. |
| `src/context_model.py`, `src/train_context.py` | Add title and training-page traffic features, fit Context Boost and freeze three validation cutoffs. |
| `src/audit_misses.py` | Rebuild the missed-date review from the frozen model, test pages and labels. |
| `src/train_peaks.py` | Fit models, select thresholds on validation articles and evaluate the test articles. |
| `src/audit_peaks.py` | Rebuild test counts from the site index, check sensitivity to timing and audit evidence retrieval. |
| `src/discovery.py`, `src/prototype.py`, `web/` | Serve the article catalog, chart data, filtered results and local browser app. |
| `src/evidence.py`, `src/explain_llm.py` | Retrieve linked reporting, check model output and provide the optional language model client. |
| `results/context_model.json`, `results/peak_model.json`, `results/local_model.json` | Fitted trees and frozen decision rules. |
| `results/context_index.csv`, `results/peak_index.csv` | Detections across all article sets, including training and control pages. Only held-out event pages enter the headline metrics. |

The original CSE 881 collection scripts, `src/run_all.py` pipeline, baselines, neural detector, classifier and CNN experiments remain available. The original pipeline rebuilds a smaller study. It does not reproduce the expanded experiment. The historical `explain_llm.py --score` and `--warm` commands make paid API requests and are unnecessary for normal use.

Pageview counts come from [Wikimedia Analytics](https://wikimedia.org/api/rest_v1/). Event excerpts and article links are from [Wikipedia Current Events](https://en.wikipedia.org/wiki/Portal:Current_events), contributed by Wikipedia editors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each evidence panel links to the dated portal page and any original reporting URLs in the archive.
