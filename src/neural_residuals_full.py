import csv
import gzip
import math
from collections import defaultdict
from datetime import date, timedelta

import torch
from torch.utils.data import DataLoader

from neural_detector import PageViewCNN
from train_neural import ROOT, PageViewDataset, WINDOW

PAGEVIEWS = ROOT / "data/processed/pageviews_clean.csv.gz"
SPLITS = ROOT / "data/processed/article_split.csv"
MODEL_PATH = ROOT / "results/neural_larger.pt"
OUTPUT = ROOT / "results/neural_validation_residuals_full.csv"


def load_full_validation():
    with SPLITS.open(encoding="utf-8", newline="") as f:
        val_titles = [
            row["article"]
            for row in csv.DictReader(f)
            if row["split"] == "validation"
        ]

    selected = set(val_titles)
    series = defaultdict(list)

    with gzip.open(
        PAGEVIEWS, "rt", encoding="utf-8", newline=""
    ) as f:
        for row in csv.DictReader(f):
            article = row["article"]

            if article not in selected:
                continue

            views = float(row["views"])

            if not math.isfinite(views) or views < 0:
                continue

            series[article].append((
                date.fromisoformat(row["date"]),
                views
            ))

    for article in series:
        series[article].sort(key=lambda x: x[0])

    return series, val_titles


class FullValidationDataset(PageViewDataset):
    def __init__(self, series, articles):
        self.series = series
        self.samples = []

        for article in articles:
            points = series.get(article, [])
            streak = 0
            previous_day = None

            for i, (day, _) in enumerate(points):
                if (
                    previous_day is not None
                    and day == previous_day + timedelta(days=1)
                ):
                    streak += 1
                else:
                    streak = 1

                previous_day = day

                if streak >= WINDOW + 1:
                    self.samples.append((article, i))


def main():
    series, val_titles = load_full_validation()
    dataset = FullValidationDataset(series, val_titles)

    print("Validation articles in split:", len(val_titles))
    print("Validation articles with data:", len(series))
    print("Full validation windows:", len(dataset))

    if len(dataset) == 0:
        raise RuntimeError("No validation windows found.")

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    model = PageViewCNN()
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )
    model.eval()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    positive = 0
    negative = 0
    total = 0

    with OUTPUT.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "article",
                "date",
                "actual_views",
                "predicted_views",
                "residual"
            ]
        )
        writer.writeheader()

        with torch.inference_mode():
            for x, y in loader:
                predictions = model(x).tolist()

                for predicted_log in predictions:
                    article, index = dataset.samples[total]
                    day, actual_views = series[article][index]

                    residual = (
                        math.log1p(actual_views) - predicted_log
                    )

                    writer.writerow({
                        "article": article,
                        "date": day.isoformat(),
                        "actual_views": actual_views,
                        "predicted_views": max(
                            0.0, math.expm1(predicted_log)
                        ),
                        "residual": residual
                    })

                    positive += residual > 0
                    negative += residual < 0
                    total += 1

    print("\nFULL CNN VALIDATION COMPLETE")
    print("Total predictions:", total)
    print("Positive residuals:", positive)
    print("Negative residuals:", negative)
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
