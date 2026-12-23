from datetime import datetime, timezone
from io import BytesIO
import base64
import math
from PIL import Image, UnidentifiedImageError
import torch
from torch import nn


class LSTMModel(nn.Module):
    def __init__(self, inputs: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, sequence):
        output, _ = self.lstm(sequence)
        return self.head(output[:, -1])


class ChartCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4))

    def forward(self, image):
        return self.network(image)


def unavailable(name, detail):
    return {'engine': name, 'status': 'unavailable', 'timestamp': datetime.now(timezone.utc).isoformat(), 'signal': None, 'confidence': None, 'detail': detail}


def analyze_image(encoded):
    if not encoded:
        return unavailable('cnn', 'No chart image supplied; model is untrained.')
    try:
        raw = base64.b64decode(encoded.split(',')[-1], validate=True)
        if len(raw) > 5_000_000:
            raise ValueError('Image exceeds 5 MB')
        with Image.open(BytesIO(raw)) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError('Image dimensions too large')
            image.verify()
        return unavailable('cnn', 'Image validated; CNN is untrained and produces no detections.')
    except (ValueError, UnidentifiedImageError, OSError):
        return unavailable('cnn', 'Invalid or oversized image; no analysis performed.')


def baseline(frame, window):
    returns = frame.close.pct_change().dropna().tail(window)
    if len(returns) < window:
        return unavailable('baseline', 'Insufficient history.')
    mean = float(returns.mean())
    volatility = float(returns.std())
    signal = max(-1., min(1., mean / max(volatility, 1e-9)))
    return {'engine': 'baseline', 'status': 'demo', 'timestamp': datetime.now(timezone.utc).isoformat(), 'signal': signal, 'confidence': 0.2, 'return_per_step': mean, 'volatility': volatility, 'detail': 'Untrained historical mean-return research baseline; not a validated model.'}
