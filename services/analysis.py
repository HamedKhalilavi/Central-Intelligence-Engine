"""Orchestrate the configured research analysis pipeline."""

import numpy as np

from core.data.synthetic import sample_data
from core.evaluation.metrics import walk_forward
from core.fusion.ensemble import fuse
from core.indicators.calculations import features
from engines.baseline.model import baseline
from engines.cnn.validation import analyze_image
from engines.status import unavailable


def analyze_market(config):
    if any(not np.isfinite(value) or value < 0 for value in config.weights.values()) or sum(config.weights.values()) <= 0:
        raise ValueError('Weights must be finite, nonnegative and have a positive total.')
    frame = features(sample_data(config.timeframe), config.window)
    signals = [baseline(frame, config.window), unavailable('lstm', 'Untrained LSTM architecture; no prediction.'), analyze_image(config.image), unavailable('llm', 'No provider configured; submitted text was not analyzed.')]
    candles = []
    for _, row in frame.iterrows():
        item = {'timestamp': row.timestamp.isoformat()}
        for key in ['open', 'high', 'low', 'close', 'volume', 'sma', 'ema', 'bollinger_upper', 'bollinger_lower', 'vwap', 'rsi', 'macd', 'atr']:
            item[key] = float(row[key]) if np.isfinite(row[key]) else None
        candles.append(item)
    result = fuse(signals, config.weights, candles[-1]['close'], candles[-1]['timestamp'], config.timeframe, config.horizon, config.risk)
    return {'source': 'Synthetic sample data — not live; instrument is a label only', 'config': config.model_dump(exclude={'image', 'fundamental_text'}), 'candles': candles, 'engines': signals, 'central': result, 'backtest': walk_forward(frame, config.window)}
