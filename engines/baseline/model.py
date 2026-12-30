"""Untrained historical mean-return baseline implementation."""

from datetime import datetime, timezone

from engines.status import unavailable


def baseline(frame, window):
    returns = frame.close.pct_change().dropna().tail(window)
    if len(returns) < window:
        return unavailable('baseline', 'Insufficient history.')
    mean = float(returns.mean())
    volatility = float(returns.std())
    signal = max(-1., min(1., mean / max(volatility, 1e-9)))
    return {'engine': 'baseline', 'status': 'demo', 'timestamp': datetime.now(timezone.utc).isoformat(), 'signal': signal, 'confidence': 0.2, 'return_per_step': mean, 'volatility': volatility, 'detail': 'Untrained historical mean-return research baseline; not a validated model.'}
