from torch import nn


class Encoder(nn.Module):
    def __init__(self, history, features, width):
        super().__init__()
        self.layers = nn.LSTM(features, width, num_layers=2, batch_first=True)

    def forward(self, x):
        return self.layers(x)[0][:, -1]
