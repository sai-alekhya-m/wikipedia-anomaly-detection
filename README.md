# WikiPulse

WikiPulse finds unusual spikes in English Wikipedia traffic and helps you investigate what happened around them. Search an article, compare its pageviews with another article, and read nearby reports from Wikipedia’s Current Events portal.

The archive includes **38,270 peaks from 2023–2025**. The trained models run locally. You can explore the archive without an API key, training a model, or installing Node.js.

[Run the website](#run-the-website) · [Try an example](#try-an-example) · [Final report (PDF)](docs/final-report/CSE881-WikiPulse-Final-Report.pdf) · [Evaluation notebook](notebooks/WikiPulse.ipynb)

## Run the website

You’ll need **Python 3.11 or newer** and **[Git LFS](https://git-lfs.com/)**. Open a terminal in the project folder, where you see `requirements.txt` and the `src` directory.

### 1. Download the data

If you already have the full data files, skip this step. Otherwise, run these commands in your Git checkout to download the large files.

```bash
git lfs install --local
git lfs pull
```

### 2. Install and start

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/prototype.py
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/prototype.py
```

On Windows, replace `-3.11` with your installed Python version if needed.

### 3. Open WikiPulse

Wait for the terminal to print the address, then open **[http://127.0.0.1:8765](http://127.0.0.1:8765)**. The first launch builds an index of 25,762,095 daily observations in `.cache/`. Later runs reuse it.

Keep the terminal open while you browse. Press **Ctrl+C** to stop. To start again, run `.venv/bin/python src/prototype.py` on macOS or Linux, or repeat the last PowerShell command on Windows.

<details>
<summary>Troubleshooting</summary>

- **Address already in use** — Add `--port 8766` to the server command and open [http://127.0.0.1:8766](http://127.0.0.1:8766).
- **Missing or invalid pageview data** — Run `git lfs pull` in the repository root. Check that `data/processed/pageviews_v2.csv.gz` is a full gzip archive. A small text file is a Git LFS pointer.
- **PyTorch won’t install** — For the three boosted models and evidence browser, install `numpy` and `pandas` in the virtual environment with `python -m pip install numpy pandas`. The app hides unavailable detectors.

</details>

## Try an example

1. Press **/** and search for **DeepSeek**. Open the article in **Explorer** with **Context Boost** and **Balanced** selected.
2. Select the **January 28, 2025** peak. You should see **860,907 views**. Choose **View evidence** and compare the dates of nearby reports with the traffic peak. A nearby story is a clue. The timing alone cannot establish a cause.
3. Choose **Compare** to overlay another article, or download **Case notes** to save the measurements and source links.

![WikiPulse showing the DeepSeek traffic spike and nearby reporting](docs/final-report/wikipulse.png)

Use **Discover** to browse peaks by year, topic or event match. **Models** shows how many labeled events each detector missed. Try **Focused** for fewer alerts or **Broad** for more coverage. **Balanced** had the highest validation F1 of the three settings.

The server runs on your computer. Shared links work for teammates running a copy at the same address. Bookmarks stay in your browser. Looking up titles outside the archive requires a connection to Wikimedia.

## Host on Render

Use the Free web service in [render.yaml](render.yaml) on the **project-complete** branch. For manual setup use Python 3.12.10, build with `pip install numpy==2.2.6 && python src/render_archive.py`, start with `python src/prototype.py` and set the health check to `/healthz`. The site uses Render’s port and HTTPS hostname. A cold start may take a minute.

The hosted app loads a compressed copy of the full pageview matrix. It computes peer features on demand to save memory. All 13 detectors are available for archive pages. Event CNN and Neural forecast use the trained weights exported to NumPy. STL and Isolation Forest use saved peak dates from the study, including its shared forest. Their daily baselines are unavailable. Run `python src/export_web_models.py` with the full dependencies and LFS data to refresh these exports after training. If the archive or catalog changes, run `python src/render_archive.py --pack` locally with LFS data before deploying and commit both updated snapshot files.

For live answers add `OPENAI_API_KEY` in the service’s **Environment** settings. Anyone visiting the public app can use that quota. Uncached attempts are limited to 4 per minute and 20 per hour across visitors per process. Counters reset on restart and are not a billing cap.

## Optional AI explanations

Select **Explain this spike** for a short explanation. Open **Sources** for quotes and links or ask a follow-up. The **Spike detection** panel separates exact dates, peaks one or two days away and misses. Select a matching detector to see its chart. For live answers, set `OPENAI_API_KEY` in the server environment or in a local, ignored `.env` file in the repository root. Never commit a real key.

The browser sends a question only after a visitor clicks Explain this spike or submits a follow-up. For an uncached answer, the server sends OpenAI the question, previous question in this dialog, selected article, seven days of traffic, detector matches, related traffic, up to five local excerpts for the selected date and up to two for a different peak on that page. This can incur API charges. The website uses the existing `gpt-4o-mini` client. It checks source IDs, exact quoted passages, selected counts and phrases that overstate causality. Links come from the archive. Expand Sources to inspect the matching words. Those checks cannot verify every claim. Review the excerpts.

If there is no relevant excerpt, the app skips generation. When checks fail or the service or key is unavailable, the site shows a labeled archive summary. Custom questions may only receive general context in this case. The server caches validated replies in `.cache/insights/` using a hash of the model, instructions, evidence and question. The browser never receives the key.

## CSE 881 report and example run

[Final report (PDF)](docs/final-report/CSE881-WikiPulse-Final-Report.pdf) · [Editable ACM source](docs/final-report/main.tex) · [Executed evaluation notebook](notebooks/WikiPulse.ipynb)

To reproduce the reported comparison from saved predictions, install JupyterLab in a Python 3.11 or newer environment and start it from the repository root.

```bash
python -m pip install jupyterlab
python -m jupyter lab notebooks/WikiPulse.ipynb
```

Select **Run → Run All Cells**. Leave `REFIT = False` for the sample run. This mode reads the labels, split assignments and predictions with the Python standard library. It recomputes alert and event counts for the event CNN with its young-page rule, Peak Boost and Context Boost. It also checks every missed test date and compares the same dates shifted by four weeks. The notebook reports the remaining historical baselines from saved counts. No API key or full traffic download is needed for this check.

Expected Balanced output is **7,470 alerts, 3,163 matched alerts, 3,168 covered dates and 0.3921 F1**. To retrain, follow the full experiment instructions below in a separate checkout with Git LFS files present. To rebuild the report, open `docs/final-report/main.tex` with XeLaTeX and BibTeX, or run `tectonic main.tex` inside that directory. Keep the bibliography, plot data and screenshot alongside the source.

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

[Read the experiment notes](docs/report_notes.md) · [Model results](results/context_metrics.json) · [Evidence audit](results/context_audit.json)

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
