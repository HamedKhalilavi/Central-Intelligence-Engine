"""Weighted fusion of fresh engine signals."""

from datetime import datetime, timedelta, timezone
import math

from core.data.synthetic import INTERVALS


def fuse(signals, weights, last_price, last_time, timeframe, horizon, risk):
    now = datetime.now(timezone.utc)
    usable = []
    for item in signals:
        try:
            timestamp = datetime.fromisoformat(item['timestamp'])
            age = (now - timestamp).total_seconds()
            signal, confidence = item['signal'], item['confidence']
            if item['status'] not in ('available', 'demo') or not (0 <= age <= 300) or not (-1 <= signal <= 1 and 0 <= confidence <= 1):
                continue
            weight = weights.get(item['engine'], 0)
            if weight > 0:
                usable.append((item, weight))
        except (KeyError, TypeError, ValueError):
            continue
    if not usable:
        return {'direction': 'unavailable', 'confidence': 0, 'forecast': [], 'explanation': 'No fresh, valid weighted signals.', 'supporting': [], 'conflicting': [], 'risk': 'Insufficient data'}
    total = sum(weight for _, weight in usable)
    score = sum(item['signal'] * weight / total for item, weight in usable)
    agreement = max(0, 1 - sum(abs(item['signal'] - score) * weight / total for item, weight in usable) / 2)
    coverage = total / sum(weights.values()) if sum(weights.values()) else 0
    confidence = min(0.5, sum(item['confidence'] * weight / total for item, weight in usable) * agreement * coverage)
    direction = 'up' if score > .05 else 'down' if score < -.05 else 'neutral'
    forecast = []
    base = next((item for item, _ in usable if item['engine'] == 'baseline'), None)
    if base:
        start = datetime.fromisoformat(last_time)
        for step in range(1, horizon + 1):
            price = last_price * (1 + base['return_per_step']) ** step
            band = last_price * base['volatility'] * math.sqrt(step) * risk
            forecast.append({'timestamp': (start + timedelta(seconds=INTERVALS[timeframe] * step)).isoformat(), 'value': price, 'lower': max(0, price - band), 'upper': price + band})
    supporting = [item['engine'] for item, _ in usable if item['signal'] * score >= 0]
    conflicting = [item['engine'] for item, _ in usable if item['signal'] * score < 0]
    return {'direction': direction, 'confidence': confidence, 'score': score, 'forecast': forecast, 'expected_volatility': base['volatility'] if base else None, 'supporting': supporting, 'conflicting': conflicting, 'risk': 'Research only; forecasts and bands are unvalidated.', 'explanation': 'Confidence reflects signal confidence, agreement and weighted engine coverage. Demo baseline is not a trained model.'}
