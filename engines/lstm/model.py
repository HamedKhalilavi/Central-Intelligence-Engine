"""Untrained LSTM architecture retained for future model training."""

from torch import nn


class LSTMModel(nn.Module):
    def __init__(self, inputs: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, sequence):
        output, _ = self.lstm(sequence)
        return self.head(output[:, -1])
