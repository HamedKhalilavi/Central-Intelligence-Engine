"""Technical indicators and derived candle features."""

import numpy as np
import pandas as pd


def features(frame: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    result = frame.copy()
    close = result['close']
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    result['rsi'] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    result.loc[(loss == 0) & (gain > 0), 'rsi'] = 100
    result.loc[(loss == 0) & (gain == 0), 'rsi'] = 50
    result['ema'] = close.ewm(span=window, adjust=False, min_periods=window).mean()
    result['sma'] = close.rolling(window).mean()
    result['macd'] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    result['macd_signal'] = result['macd'].ewm(span=9, adjust=False).mean()
    deviation = close.rolling(window).std(ddof=0)
    result['bollinger_upper'] = result['sma'] + 2 * deviation
    result['bollinger_lower'] = result['sma'] - 2 * deviation
    true_range = pd.concat([(result.high - result.low), (result.high - close.shift()).abs(), (result.low - close.shift()).abs()], axis=1).max(axis=1)
    result['atr'] = true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    typical = (result.high + result.low + close) / 3
    result['vwap'] = (typical * result.volume).cumsum() / result.volume.cumsum().replace(0, np.nan)
    result['returns'] = close.pct_change()
    result['volatility'] = result['returns'].rolling(window).std()
    result['momentum'] = close.pct_change(window)
    result['volume_change'] = result.volume.pct_change().replace([np.inf, -np.inf], np.nan)
    result['hour_sin'] = np.sin(2 * np.pi * result.timestamp.dt.hour / 24)
    result['hour_cos'] = np.cos(2 * np.pi * result.timestamp.dt.hour / 24)
    return result
