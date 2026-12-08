import csv
import gzip
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from history_adaptive_detector import score_short_history

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data/processed/article_split.csv"
PAGEVIEWS = ROOT / "data/processed/pageviews_clean.csv.gz"

BUCKETS = ("7-13", "14-27", "28-55")


def bucket(history_days):
    if history_days <= 13:
        return "7-13"
    if history_days <= 27:
        return "14-27"
    return "28-55"


def main():
    with SPLITS.open(encoding="utf-8", newline="") as f:
        validation = {
            row["article"]
            for row in csv.DictReader(f)
            if row["split"] == "validation"
        }

    series = defaultdict(list)

    with gzip.open(
        PAGEVIEWS, "rt", encoding="utf-8", newline=""
    ) as f:
        for row in csv.DictReader(f):
            if row["article"] in validation:
                series[row["article"]].append((
                    date.fromisoformat(row["date"]),
                    float(row["views"]),
                    True
                ))

    total = Counter()
    full_flags = Counter()
    no_reliability_flags = Counter()
    no_weekday_flags = Counter()

    for article, points in series.items():
        full = score_short_history(
            points, use_reliability=True
        )
        without = score_short_history(
            points, use_reliability=False
        )

        without_weekday = score_short_history(
            points, use_weekday=False
        )

        assert len(full) == len(without) == len(without_weekday)

        for a, b, c in zip(full, without, without_weekday):
            assert a["date"] == b["date"] == c["date"]

            group = bucket(a["history_days"])
            total[group] += 1

            if a["flagged"]:
                full_flags[group] += 1

            if b["flagged"]:
                no_reliability_flags[group] += 1

            if c["flagged"]:
                no_weekday_flags[group] += 1

    print("HISTORY-ADAPTIVE ABLATION")
    print("Validation articles:", len(series))

    for group in BUCKETS:
        count = total[group]

        print(f"\nHistory: {group} days")
        print("Total days:", count)
        print(
            "Full algorithm:",
            full_flags[group],
            f"({100 * full_flags[group] / count:.2f}%)"
        )
        print(
            "Without reliability:",
            no_reliability_flags[group],
            f"({100 * no_reliability_flags[group] / count:.2f}%)"
        )

        print(
            "Without weekday:",
            no_weekday_flags[group],
            f"({100 * no_weekday_flags[group] / count:.2f}%)"
        )

    print("\nTotal full flags:", sum(full_flags.values()))
    print(
        "Total without reliability:",
        sum(no_reliability_flags.values())
    )

    print(
    "Total without weekday:",
    sum(no_weekday_flags.values())
    )


if __name__ == "__main__":
    main()
