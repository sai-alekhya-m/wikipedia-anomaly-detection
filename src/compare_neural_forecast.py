import math
import torch
from torch.utils.data import DataLoader

from neural_detector import PageViewCNN
from train_neural import ROOT, load_data, PageViewDataset

_, _, val_titles = load_data()
series, _, _ = load_data()

dataset = PageViewDataset(series, val_titles)
loader = DataLoader(dataset, batch_size=128, shuffle=False)

model = PageViewCNN()
model.load_state_dict(
    torch.load(
        ROOT / "results/neural_pilot.pt",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

cnn_error = 0.0
median_error = 0.0
count = 0

with torch.inference_mode():
    for x, y in loader:
        cnn_prediction = model(x)

        # Simple baseline: median log views over last 7 days
        median_prediction = x[:, 0, -7:].median(dim=1).values

        cnn_error += (cnn_prediction - y).abs().sum().item()
        median_error += (median_prediction - y).abs().sum().item()
        count += len(y)

print("Validation windows:", count)
print("CNN log-MAE:", round(cnn_error / count, 4))
print("7-day median log-MAE:", round(median_error / count, 4))
