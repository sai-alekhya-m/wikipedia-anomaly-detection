import csv
import gzip
from collections import defaultdict
from datetime import date
from pathlib import Path

from history_adaptive_detector import score_short_history

ROOT = Path(__file__).resolve().parent.parent

PAGEVIEWS = ROOT / "data/processed/pageviews_clean.csv.gz"
SPLITS = ROOT / "data/processed/article_split.csv"
OUTPUT = ROOT / "results/history_adaptive_validation.csv"

FIELDS = [
    "article", "date", "views", "predicted_views",
    "history_days", "weekday_observations",
    "reliability", "score", "flagged"
]


def main():
    with SPLITS.open(encoding="utf-8", newline="") as f:
        validation_articles = {
            row["article"]
            for row in csv.DictReader(f)
            if row["split"] == "validation"
        }

    series = defaultdict(list)

    with gzip.open(
        PAGEVIEWS, "rt", encoding="utf-8", newline=""
    ) as f:
        for row in csv.DictReader(f):
            article = row["article"]

            if article in validation_articles:
                series[article].append((
                    date.fromisoformat(row["date"]),
                    float(row["views"]),
                    True
                ))

    results = []

    for article, points in series.items():
        scored = score_short_history(points)

        for row in scored:
            results.append({
                "article": article,
                **row
            })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)

    flagged = [r for r in results if r["flagged"]]

    print("Validation articles with data:", len(series))
    print("Short-history predictions:", len(results))
    print("Flagged anomaly days:", len(flagged))
    print(
        "Articles with anomalies:",
        len({r["article"] for r in flagged})
    )

    print("\nTop 5 candidate anomalies:")

    for row in sorted(
        flagged, key=lambda r: r["score"], reverse=True
    )[:5]:
        print(
            row["article"],
            row["date"],
            "History:", row["history_days"],
            "Score:", row["score"]
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
