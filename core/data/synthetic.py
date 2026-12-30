"""Deterministic synthetic OHLCV data for the research dashboard."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

INTERVALS = {'1m': 60, '5m': 300, '15m': 900, '30m': 1800, '1h': 3600, '4h': 14400, '1d': 86400}


def sample_data(timeframe: str, count: int = 180) -> pd.DataFrame:
    seconds = INTERVALS[timeframe]
    end = int(datetime.now(timezone.utc).timestamp()) // seconds * seconds - seconds
    rng = np.random.default_rng(42)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.006, count)))
    opening = np.r_[100, close[:-1]]
    spread = rng.uniform(0.001, 0.008, count)
    return pd.DataFrame({'timestamp': pd.to_datetime([end - seconds * (count - 1 - i) for i in range(count)], unit='s', utc=True), 'open': opening, 'high': np.maximum(opening, close) * (1 + spread), 'low': np.minimum(opening, close) * (1 - spread), 'close': close, 'volume': rng.uniform(100, 1000, count)})
