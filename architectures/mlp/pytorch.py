from torch import nn


class Encoder(nn.Module):
    def __init__(self, history, features, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(), nn.Linear(history * features, 4 * width), nn.Tanh(),
            nn.Linear(4 * width, 2 * width), nn.Tanh(),
            nn.Linear(2 * width, width), nn.Tanh(),
        )

    def forward(self, x):
        return self.layers(x)
