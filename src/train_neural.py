import csv
import gzip
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from neural_detector import PageViewCNN

ROOT = Path(__file__).resolve().parent.parent
PAGEVIEWS = ROOT / "data/processed/pageviews_clean.csv.gz"
SPLITS = ROOT / "data/processed/article_split.csv"
OUTPUT = ROOT / "results/neural_larger.pt"

WINDOW = 56
MAX_WINDOWS_PER_ARTICLE = 200

torch.manual_seed(42)


def load_data():
    with SPLITS.open(encoding="utf-8", newline="") as f:
        splits = list(csv.DictReader(f))

    train_titles = [
        row["article"] for row in splits
        if row["split"] == "train"
    ][:300]

    val_titles = [
        row["article"] for row in splits
        if row["split"] == "validation"
    ][:60]  

    selected = set(train_titles + val_titles)
    series = defaultdict(list)

    with gzip.open(PAGEVIEWS, "rt", encoding="utf-8", newline="") as f:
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
        series[article].sort(key=lambda item: item[0])

    return series, train_titles, val_titles


class PageViewDataset(Dataset):
    def __init__(self, series, articles):
        self.series = series
        self.samples = []

        for article in articles:
            points = series.get(article, [])
            streak = 0
            previous_day = None
            count = 0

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
                    count += 1

                    if count >= MAX_WINDOWS_PER_ARTICLE:
                        break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        article, target_index = self.samples[index]
        points = self.series[article]

        history = points[target_index - WINDOW:target_index]
        target_views = points[target_index][1]

        x = torch.zeros(8, WINDOW, dtype=torch.float32)

        for t, (day, views) in enumerate(history):
            x[0, t] = math.log1p(views)
            x[day.weekday() + 1, t] = 1.0

        y = torch.tensor(
            math.log1p(target_views),
            dtype=torch.float32
        )

        return x, y


def main():
    series, train_titles, val_titles = load_data()

    train_dataset = PageViewDataset(series, train_titles)
    val_dataset = PageViewDataset(series, val_titles)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("No valid training or validation windows.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=128,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    model = PageViewCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.SmoothL1Loss()

    print("Device: CPU")
    print("Training windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))

    best_val_loss = float("inf")

    for epoch in range(1, 6):
        model.train()
        total_train_loss = 0

        for x, y in train_loader:
            optimizer.zero_grad()

            predictions = model(x)
            loss = criterion(predictions, y)

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * len(y)

        train_loss = total_train_loss / len(train_dataset)

        model.eval()
        total_val_loss = 0

        with torch.no_grad():
            for x, y in val_loader:
                predictions = model(x)
                loss = criterion(predictions, y)
                total_val_loss += loss.item() * len(y)

        val_loss = total_val_loss / len(val_dataset)

        print(
            f"Epoch {epoch}/5 | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), OUTPUT)

    print("Best validation loss:", round(best_val_loss, 4))
    print("Saved model:", OUTPUT)


if __name__ == "__main__":
    main()
