import torch
import torch.nn as nn


class PageViewCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(8, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Dropout(0.1),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


if __name__ == "__main__":
    print("PyTorch version:", torch.__version__)

    model = PageViewCNN()

    # Sample input: 4 articles/windows, 8 features, 56 days
    sample_input = torch.randn(4, 8, 56)

    predictions = model(sample_input)

    print("Input shape:", sample_input.shape)
    print("Output shape:", predictions.shape)
    print("Model initialized successfully!")
