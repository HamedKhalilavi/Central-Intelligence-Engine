import json
import sqlite3
from pathlib import Path
from typing import Literal
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .data import sample_data, INTERVALS
from .indicators import features
from .engines import unavailable, analyze_image, baseline
from .fusion import fuse
from .evaluation import walk_forward

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title='Market Intelligence Research MVP')


class Config(BaseModel):
    market: Literal['crypto', 'stocks', 'forex', 'commodities'] = 'stocks'
    instrument: str = Field(default='SAMPLE', min_length=1, max_length=30)
    timeframe: Literal['1m', '5m', '15m', '30m', '1h', '4h', '1d'] = '1h'
    horizon: int = Field(default=8, ge=1, le=50)
    window: int = Field(default=14, ge=2, le=60)
    indicators: list[Literal['sma', 'ema', 'bollinger', 'vwap']] = ['sma', 'ema']
    weights: dict[Literal['baseline', 'lstm', 'cnn', 'llm'], float] = {'baseline': 1, 'lstm': 1, 'cnn': 1, 'llm': 1}
    risk: float = Field(default=2, ge=0.5, le=4)
    fundamental_text: str = Field(default='', max_length=10000)
    image: str = Field(default='', max_length=7000000)


@app.get('/')
def index():
    return FileResponse(ROOT / 'static' / 'index.html')


@app.post('/api/analyze')
def analyze(config: Config):
    if any(not np.isfinite(value) or value < 0 for value in config.weights.values()) or sum(config.weights.values()) <= 0:
        raise HTTPException(422, 'Weights must be finite, nonnegative and have a positive total.')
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


def database():
    connection = sqlite3.connect(ROOT / 'profiles.db')
    connection.execute('CREATE TABLE IF NOT EXISTS profiles (name TEXT PRIMARY KEY, config TEXT NOT NULL)')
    return connection


@app.get('/api/profiles')
def profiles():
    with database() as connection:
        return {name: json.loads(config) for name, config in connection.execute('SELECT name, config FROM profiles ORDER BY name')}


@app.put('/api/profiles/{name}')
def save_profile(name: str, config: Config):
    if not name.strip() or len(name) > 60:
        raise HTTPException(422, 'Invalid profile name')
    with database() as connection:
        connection.execute('INSERT OR REPLACE INTO profiles VALUES (?, ?)', (name, config.model_dump_json(exclude={'image', 'fundamental_text'})))
    return {'saved': name}
