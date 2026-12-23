# Market Intelligence Research MVP

Local research dashboard using synthetic OHLCV data. It is not investment advice or an execution system. The instrument and market fields are labels for the sample data; they do not fetch real prices.

## Run

Python 3.11+ is recommended. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Run tests with `python -m unittest discover -s tests`.

The original `main.py` and `core/datamaker.py` are preserved as a separate Yahoo Finance data collection script. Its files are not used by the dashboard. Yahoo availability and interval limits vary.

## What works

The API produces deterministic synthetic candles at the selected interval, mathematical indicators, a mean-return research baseline, a weighted fusion result, and a strictly chronological one-step walk-forward baseline with transaction costs. The chart supports zoom, pan, overlays and a timestamp-aligned baseline curve with a heuristic volatility band. Profiles are stored locally in SQLite. The chart image is validated and fundamental text accepted, but neither generates a signal.

The LSTM and CNN are untrained PyTorch architectures: there is no trained model, inference, pattern detection, or accuracy claim. The LLM provider is not implemented. Only the explicitly labeled baseline can produce a signal; its confidence is an arbitrary conservative research score, not a calibrated probability. The band is not a statistical confidence interval. Market, instrument, and fundamental input do not change the synthetic data or the result. Context timeframes, provider adapters, real-data validation, model training, adaptive weighting and financial report ingestion remain future work. The backtest is a simplified sum of per-period returns, not an investable performance estimate. Avoid treating sample results as market evidence.

The default configuration weights all four engines equally; missing engines lower fusion confidence. Set the baseline weight to zero to see the unavailable state. RSI, MACD, ATR, return, volatility, momentum, volume and time features are computed server-side; SMA, EMA, Bollinger bands and cumulative VWAP can be drawn as overlays. VWAP here is cumulative over the sample, not session-reset.
