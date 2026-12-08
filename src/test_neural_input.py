import csv
import gzip
import math
from collections import deque
from datetime import date, timedelta
from pathlib import Path

import torch
from neural_detector import PageViewCNN

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/pageviews_clean.csv.gz"

window = deque(maxlen=57)
last_article = None
last_day = None

with gzip.open(DATA, "rt", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        article = row["article"]
        day = date.fromisoformat(row["date"])
        views = float(row["views"])

        if not math.isfinite(views) or views < 0:
            window.clear()
            last_day = None
            continue

        if (
            article != last_article
            or (last_day is not None
                and day != last_day + timedelta(days=1))
        ):
            window.clear()

        window.append((day, views))
        last_article = article
        last_day = day

        if len(window) == 57:
            break

if len(window) < 57:
    raise RuntimeError("No complete 57-day sequence found.")

# 8 features, 56 historical days
X = torch.zeros((8, 56), dtype=torch.float32)

for t, (day, views) in enumerate(list(window)[:56]):
    X[0, t] = math.log1p(views)
    X[day.weekday() + 1, t] = 1.0

# Next-day target
target = torch.tensor(
    math.log1p(window[-1][1]),
    dtype=torch.float32
)

model = PageViewCNN()
model.eval()

with torch.no_grad():
    prediction = model(X.unsqueeze(0))

print("Article:", article)
print("Input shape:", X.shape)
print("Target date:", window[-1][0])
print("Actual next-day views:", window[-1][1])
print("Target log views:", round(target.item(), 4))
print("Prediction shape:", prediction.shape)
print("CNN forward pass successful!")
