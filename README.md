# Central Intelligence Engine

A local market research dashboard built with FastAPI. The dashboard uses deterministic synthetic OHLCV data; market and instrument fields are labels and do not fetch live prices. It is not investment advice or a trading system.

## Run

Python 3.11+ is recommended. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. Run the test suite with `python -m unittest discover -s tests`.

`main.py` remains the command-line entry point for the separate Yahoo Finance CSV collector. The dashboard entry point is `app.main:app`.

## Architecture

- `app/` contains the FastAPI application, request schemas, and HTTP routes. The existing dashboard remains in `static/index.html`.
- `core/data/`, `core/indicators/`, `core/evaluation/`, and `core/fusion/` hold reusable market data, feature, evaluation, and signal-combination logic.
- `engines/` keeps baseline, LSTM, CNN, and LLM responsibilities separate. The baseline is a demo research calculation. LSTM and CNN definitions are untrained; the CNN path only validates images. No LLM provider is configured.
- `services/analysis.py` assembles the dashboard analysis pipeline. `services/market_data/` contains the separate Yahoo Finance collection adapter.
- `storage/profiles.py` owns SQLite profile access. It uses the existing project-level `profiles.db` by default; set `CIE_PROFILES_DB` to select another local database file.
- `tests/` contains unit and API contract checks.
- `data/raw/` stores collector output and is excluded from Git.

The older `app.data`, `app.indicators`, `app.evaluation`, `app.fusion`, `app.engines`, and `core.datamaker` import paths remain as small compatibility exports. New code should import from the package that owns the responsibility.

## Current behavior and limits

The API generates deterministic synthetic candles for the selected interval, calculates technical indicators, runs a historical mean-return research baseline, combines valid weighted signals, and reports a chronological one-step baseline evaluation with transaction costs. The chart supports zoom, pan, overlays, and a baseline forecast with a heuristic volatility band. Profiles are stored locally in SQLite.

The LSTM and CNN are untrained PyTorch architectures: there is no model inference or accuracy claim. The LLM provider is not implemented. Only the explicitly labeled baseline can produce a signal; its confidence is an arbitrary conservative research score, not a calibrated probability. The forecast band is not a statistical confidence interval. Fundamental text is accepted but not analyzed. Instrument and market labels do not alter the synthetic sample. The backtest is a simplified sum of per-period returns, not an investable performance estimate. VWAP is cumulative over the sample, not reset per session.
