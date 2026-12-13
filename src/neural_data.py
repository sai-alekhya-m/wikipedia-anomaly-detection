import csv
import math
from collections import Counter
from datetime import timedelta
from pathlib import Path

from detector import load_pageviews

ROOT = Path(__file__).resolve().parent.parent

PAGEVIEWS = ROOT / "data/processed/pageviews_v2.csv.gz"
if not PAGEVIEWS.is_file():
    PAGEVIEWS = ROOT / "data/processed/pageviews_clean.csv.gz"
SPLITS = ROOT / "data/processed/article_split.csv"

WINDOW_SIZE = 56


def load_splits():
    with SPLITS.open("r", encoding="utf-8", newline="") as f:
        return {
            row["article"]: row["split"]
            for row in csv.DictReader(f)
        }


def main():
    splits = load_splits()
    series = load_pageviews(PAGEVIEWS)

    counts = Counter()
    early_windows = Counter()
    early_articles = set()
    articles_with_windows = set()
    first_example = None

    for article, points in series.items():
        split = splits.get(article)

        if split is None:
            continue

        previous_day = None
        consecutive_days = 0

        for day, views, observed in points:

            if not observed or not math.isfinite(views) or views < 0:
                previous_day = None
                consecutive_days = 0
                continue

            if (
                previous_day is not None
                and day - previous_day == timedelta(days=1)
            ):
                consecutive_days += 1
            else:
                consecutive_days = 1

            previous_day = day

            # Target days with only 7–55 previous consecutive days.
            if 8 <= consecutive_days <= 56:
                early_windows[split] += 1
                early_articles.add(article)

            # 56 previous days + 1 target day
            if consecutive_days >= WINDOW_SIZE + 1:
                counts[split] += 1
                articles_with_windows.add(article)

                if first_example is None:
                    first_example = {
                        "article": article,
                        "input_start": day - timedelta(days=56),
                        "input_end": day - timedelta(days=1),
                        "target_date": day,
                        "target_views": views
                    }

    print("Articles with valid windows:", len(articles_with_windows))

    for split in ("train", "validation", "test"):
        print(f"{split} windows: {counts[split]:,}")

    print("Total windows:", sum(counts.values()))
    print("Example:", first_example)

    print("\nShort-history analysis:")
    print("Articles with short-history windows:", len(early_articles))

    for split in ("train", "validation", "test"):
        print(f"{split} short-history windows: {early_windows[split]:,}")

    print("Total short-history windows:", sum(early_windows.values()))


if __name__ == "__main__":
    main()
