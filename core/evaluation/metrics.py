"""Metrics for simple research forecasts."""

import numpy as np


def evaluate(actual, predicted, previous, fee=0.001, slippage=0.0005):
    actual, predicted, previous = map(lambda value: np.asarray(value, dtype=float), (actual, predicted, previous))
    if not len(actual) or not (len(actual) == len(predicted) == len(previous)):
        raise ValueError('Equal non-empty arrays required')
    position = np.sign(predicted - previous)
    returns = position * (actual / previous - 1) - (fee + slippage) * np.abs(np.diff(np.r_[0, position]))
    return {'mae': float(np.mean(np.abs(actual - predicted))), 'rmse': float(np.sqrt(np.mean((actual - predicted) ** 2))), 'directional_accuracy': float(np.mean(np.sign(actual - previous) == position)), 'strategy_return_sum': float(returns.sum()), 'realized_volatility': float(np.std(actual / previous - 1))}


def walk_forward(frame, window=14, fee=0.001, slippage=0.0005):
    close = frame.close.to_numpy()
    actual, predicted, previous = [], [], []
    for index in range(window + 1, len(close)):
        returns = close[index-window:index] / close[index-window-1:index-1] - 1
        previous.append(close[index-1])
        predicted.append(close[index-1] * (1 + returns.mean()))
        actual.append(close[index])
    return evaluate(actual, predicted, previous, fee, slippage)
