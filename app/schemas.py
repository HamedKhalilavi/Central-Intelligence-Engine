"""Validated HTTP request schemas."""

from typing import Literal

from pydantic import BaseModel, Field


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
