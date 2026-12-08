import math
import torch

from neural_detector import PageViewCNN
from train_neural import (
    ROOT,
    load_data,
    PageViewDataset
)

MODEL_PATH = ROOT / "results/neural_larger.pt"

# To load only the validation articles
series, _, val_titles = load_data()
dataset = PageViewDataset(series, val_titles)

model = PageViewCNN()
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

print("Validation windows:", len(dataset))
print("Model loaded successfully!\n")

# Five samples distributed across validation windows
indices = [
    round(i * (len(dataset) - 1) / 4)
    for i in range(5)
]

with torch.inference_mode():
    for index in indices:
        x, y = dataset[index]
        article, target_index = dataset.samples[index]

        target_date = series[article][target_index][0]

        predicted_log = model(
            x.unsqueeze(0)
        ).item()

        predicted_views = max(
            0.0, math.expm1(predicted_log)
        )

        actual_views = math.expm1(y.item())

        print("Article:", article)
        print("Date:", target_date)
        print("Predicted views:", round(predicted_views, 2))
        print("Actual views:", round(actual_views, 2))
        print(
            "Log residual:",
            round(y.item() - predicted_log, 4)
        )
        print("-" * 40)
