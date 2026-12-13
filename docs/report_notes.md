# Detecting and explaining attention spikes in Wikipedia pageviews

## Main finding

On 4,900 held-out event articles, **Context Boost reached 0.3921 F1**, up from 0.3789 for Peak Boost and 0.3124 for the event CNN with its young-page rule. Compared with Peak Boost, Context Boost covered 348 additional labeled dates and produced 941 additional alerts without a nearby label. Recall rose from 32.50% to 36.51%, while precision fell from 45.44% to 42.34%. The default Balanced setting maximized validation F1. A reviewer who needs fewer false alarms can choose Focused.

The experiment asks whether a peak in traffic coincides with reporting about the same article. A portal entry is an imperfect proxy for public attention. The results do not establish why people visited a page.

## Data and evaluation design

The archive spans January 1, 2023 through December 31, 2025. It contains 25,762,095 observations for 25,919 of 26,301 requested English Wikipedia articles. Charts and labels distinguish missing days from observed zeroes. Some Context Boost window features pad unobserved positions with zero, which can accentuate changes near gaps and archive boundaries.

The study separates 24,378 event articles from 1,923 control pages. Only event articles enter the supervised benchmark. The existing SHA-256 split assigns each article to one partition. This prevents the same title from appearing in training and test, although related articles can describe the same news story across partitions.

| Partition | Articles | Distinct labeled article-days | Articles without views |
| --- | ---: | ---: | ---: |
| Training | 17,054 | 32,108 | 218 |
| Validation | 2,424 | 4,366 | 35 |
| Test | 4,900 | 8,677 | 63 |

The labels come from links in Wikipedia Current Events. The evaluation counts an alert as matched if a labeled date for that article falls within two calendar days of the alert. The new detectors mark individual peak dates. Some older detectors merge consecutive alerts into intervals and receive the same margin around the interval. Precision counts matched alerts divided by all alerts on labeled pages. Recall counts distinct covered article-days divided by all labeled article-days, including pages with no observations. One peak may cover several labeled dates. F1 is the harmonic mean of these two rates.

## Method

For each page, the detector finds local maxima of at least five views and keeps the union of the top 32 by count and the top 32 by log rise over the preceding 28 days. It uses the first day of a flat peak. The displayed baseline is the geometric mean of one plus observed views, minus one. It requires at least four observed days in the preceding 28 calendar days.

There were 736,720 training candidates, of which 24,116 were within two days of a training label. Two histogram gradient boosting classifiers used 140 iterations, a learning rate of 0.075, at most 15 leaves per tree, at least 55 samples per leaf and L2 regularization of 2.

- **Local Boost** uses 29 features describing the rise, recovery, weekday, nearby variability, page age and available history.
- **Peak Boost** adds 14 features describing prominence across the archive, comparable peaks, recurrence near the same date in adjacent years and longer-term shifts. Both variants use the same candidate set. The difference measures the incremental value of these features.

- **Context Boost** adds 49 features for a total of 92. It considers title structure and years, concentration over several days, similar dates in other years, the number of other pages rising together and traffic on up to 16 titles sharing informative words. The traffic reference uses 18,130 observed titles assigned to training by the hash rule, including eligible control pages. A training article excludes its own traffic from the aggregate counts and neighbor list. The reference never includes validation or test pages.

All three boosted models use the same candidate set. Local Boost and Peak Boost use only traffic and calendar features. Context Boost also uses article titles. Portal text, category labels, link graphs and portal dates are excluded from these predictors. Training targets and the event-page sampling frame still come from the portal. Recovery and whole-history features use later observations, making the models **retrospective**.

Context Boost used 320 boosting iterations, a learning rate of 0.065, up to 19 leaves, at least 55 examples per leaf, L2 regularization of 2 and seed 881. In exploratory validation at 180 iterations, F1 went from 0.3923 without the 13 reference features to 0.3990 with them. The final model achieved 0.4053 on validation. The comparison with Peak Boost changes several features and training settings together, so it cannot isolate the effect of shared traffic.

The validation search considered thresholds from 0.05 to 0.80 in steps of 0.01 and suppression radii of 0, 2, 4 or 7 days. Maximizing validation F1 selected 0.18 for Local Boost, 0.22 for Peak Boost and 0.19 for Context Boost. Extra peak suppression did not improve the chosen settings. The previous models had validation F1 scores of 0.3425 and 0.3861. The cutoffs were frozen before scoring the test articles. Earlier experiments had already reported results on this test set. A new time period or independently collected sample would provide stronger external validation.

## Held-out results

| Method | Alerts | Matched alerts | Covered article-days | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Context Boost (Balanced) | 7,470 | 3,163 | 3,168 | 42.34% | 36.51% | 0.3921 |
| Peak Boost | 6,169 | 2,803 | 2,820 | 45.44% | 32.50% | 0.3789 |
| Local Boost | 7,310 | 2,700 | 2,719 | 36.94% | 31.34% | 0.3391 |
| Event CNN with debut rule | 8,769 | 2,644 | 2,812 | 30.15% | 32.41% | 0.3124 |
| Event classifier | 6,499 | 1,903 | 2,071 | 29.28% | 23.87% | 0.2630 |
| Weekday median | 35,197 | 3,474 | 3,782 | 9.87% | 43.59% | 0.1610 |

The archive-level features added 0.0398 F1 over Local Boost. Relative to the CNN, Peak Boost gained 15.29 percentage points of precision and 0.09 points of recall. The weekday median recovered more dates at a much higher alert volume. This is a trade-off for a reviewer who has limited time to investigate alerts.

Resampling whole test articles 1,000 times produced a percentile 95% interval of **0.3801–0.4047** for Context Boost F1. Reusing the same article draws for both models gave a paired F1 difference of **+0.0081 to +0.0185** against Peak Boost. This describes variation across the sampled articles with the fitted models fixed. It excludes retraining uncertainty and dependence across articles about the same event.

## Sensitivity and workload

Validation F0.5 gave more weight to precision for Focused. F1 balanced precision and recall. F2 gave more weight to recall for Broad. The following counts use the held-out test articles.

| Setting | Cutoff | Alerts | Unmatched | Dates covered | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Focused | 0.39 | 3,354 | 1,277 | 2,151 | 61.93% | 24.79% | 0.3541 |
| Balanced | 0.19 | 7,470 | 4,307 | 3,168 | 42.34% | 36.51% | 0.3921 |
| Broad | 0.10 | 13,887 | 9,874 | 3,971 | 28.90% | 45.76% | 0.3543 |

Of the **5,509** dates missed by Balanced, 597 had no observed traffic within two days of the label and 1,625 had observations but no candidate peak. In the remaining 3,287 cases at least one candidate was present. Lowering the threshold to Broad recovered 803 of these dates. The other 2,484 remained below 0.10. Raising recall further will require examining data coverage and candidate selection as well as the classifier. On the website, open **Models → Inspect missed dates** to see the report, five daily counts and the strongest candidate where one exists.

## Timing and failure cases

The same 7,470 Balanced predictions were rescored with narrower windows. No weights or thresholds changed.

| Allowed distance | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Same date only | 17.47% | 15.04% | 0.1616 |
| Within one day | 37.90% | 34.09% | 0.3589 |
| Within two days | 42.34% | 36.51% | 0.3921 |

- **A one-day delay.** DeepSeek recorded 860,907 views on January 28, 2025, roughly 139 times its preceding baseline of 6,179. Its linked Current Events report appeared on January 27. This counts as a match under either expanded window and a miss under exact-date scoring.
- **A real rise without a matching label.** Juneteenth recorded 1,150,592 views on June 19, 2025, compared with a baseline of 24,555. The test labels have no corresponding date within two days. Annual interest can be substantial even when the portal does not link the page.
- **Repeated mentions.** Corruption in the Philippines had 14 labeled dates. Peak Boost flagged none. Context Boost identified September 21, 2025, which covered that date and September 23. This exposes a limitation of using short-lived maxima to recover ongoing coverage.

Performance varied by topic. F1 reached 0.4877 for arts and culture on 232 labeled dates and 0.4588 for sports on 606 dates. Health and environment reached 0.2587 on 227 dates. Differences in sample size and linking habits limit comparisons.

## Evidence retrieval and the language model

After detection, the explorer searches the five-day window for direct article links, topic links and explicit title mentions. It ranks source excerpts by timing and relevance. It can also show related pages that crossed twice their preceding same-weekday median. These signals do not change the new detector's predictions.

The audit reproduced the test counts from the same index used by the website. Among 3,163 matched test alerts, the first retrieved item reproduced a reference date and excerpt for 3,120 alerts (98.64%). The top five included a matching item for 3,161. The retrieval method and reference labels share the same portal. These figures measure internal consistency and cannot establish the factual accuracy of generated answers.

The optional language model receives the question, the preceding question in the same dialog, measured traffic, up to five excerpts near the selected peak and up to two near a second detected peak. It must cite numbered sources and quote a short passage from each. The server rejects invalid IDs, absent quotes, selected count inconsistencies and common unsupported claims of causation. Users can inspect the quoted words in context. If these checks fail, a separate archive summary supplies the measured change and timing. No report means no model call.

Three exploratory live requests informed the checks. The first answer attributed the DeepSeek peak too strongly to a nearby news story. The second distinguished Chandrayaan-3's launch and landing and cited both reports. The landing report was dated August 23, one day before the 940,655-view peak. The third answer called Juneteenth's preceding-day count of 382,541 the peak even though the peak was 1,050,352. Replaying these responses through the revised checks rejected the first and third and accepted the second. The prompt changed after the first request. This small development exercise cannot estimate overall AI accuracy. Quoted words alone cannot verify every claim or interpretation. A separate blind review on fresh cases remains necessary.

## Reproduction

Run `python src/train_peaks.py`, `python src/train_context.py`, `python src/audit_peaks.py` and `python src/audit_misses.py` in that order. The principal outputs are `results/context_metrics.json`, `results/context_index.csv`, `results/context_audit.json` and `results/context_misses.csv`. The metrics file includes the validation sweep and test breakdown by topic. Earlier comparators use `results/debut_metrics.json`, `results/class_metrics.json` and `results/metrics_v2.json`. The full article split is in `data/processed/article_split.csv`. The website’s **Discover** page can be filtered to the test set for further inspection.
