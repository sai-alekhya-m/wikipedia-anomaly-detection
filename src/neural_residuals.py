import csv
import math
import torch
from torch.utils.data import DataLoader

from neural_detector import PageViewCNN
from train_neural import ROOT, load_data, PageViewDataset

MODEL_PATH = ROOT / "results/neural_larger.pt"
OUTPUT = ROOT / "results/neural_validation_residuals.csv"


def main():
    series, _, val_titles = load_data()
    dataset = PageViewDataset(series, val_titles)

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

    rows = []
    offset = 0

    with torch.inference_mode():
        for x, y in loader:
            predictions = model(x).tolist()

            for j, predicted_log in enumerate(predictions):
                article, index = dataset.samples[offset + j]
                day, actual_views = series[article][index]

                actual_log = math.log1p(actual_views)
                residual = actual_log - predicted_log

                rows.append({
                    "article": article,
                    "date": day.isoformat(),
                    "actual_views": actual_views,
                    "predicted_views": max(
                        0.0, math.expm1(predicted_log)
                    ),
                    "residual": residual
                })

            offset += len(y)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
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
        writer.writerows(rows)

    positive = sum(row["residual"] > 0 for row in rows)
    negative = sum(row["residual"] < 0 for row in rows)

    print("Total validation predictions:", len(rows))
    print("Positive residuals:", positive)
    print("Negative residuals:", negative)

    print("\nTop 5 positive residuals:")
    top = sorted(
        rows,
        key=lambda row: row["residual"],
        reverse=True
    )[:5]

    for row in top:
        print(
            row["article"],
            row["date"],
            "Residual:",
            round(row["residual"], 4)
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
