import unittest
import numpy as np
import os
import tempfile
from unittest.mock import patch
from fastapi.testclient import TestClient
from core.data.synthetic import sample_data
from core.indicators.calculations import features
from core.evaluation.metrics import evaluate, walk_forward
from app.main import app
from engines.cnn.validation import analyze_image
from engines.status import unavailable


class MVPTests(unittest.TestCase):
    def test_indicators_and_chronology(self):
        frame = features(sample_data('5m'), 14)
        self.assertTrue(frame.timestamp.is_monotonic_increasing)
        self.assertAlmostEqual(frame.sma.iloc[-1], frame.close.tail(14).mean())
        self.assertTrue(0 <= frame.rsi.iloc[-1] <= 100)
        self.assertGreater(frame.atr.iloc[-1], 0)

    def test_evaluation(self):
        metrics = evaluate([110, 100], [105, 105], [100, 110], 0, 0)
        self.assertEqual(metrics['mae'], 5)
        self.assertEqual(metrics['directional_accuracy'], 1)
        self.assertTrue(np.isfinite(walk_forward(sample_data('1h'))['rmse']))

    def test_api_and_unavailable_engines(self):
        client = TestClient(app)
        response = client.post('/api/analyze', json={'timeframe': '5m', 'horizon': 3})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data['central']['forecast']), 3)
        self.assertEqual(data['engines'][1]['status'], 'unavailable')
        self.assertIn('Synthetic', data['source'])
        self.assertEqual(client.post('/api/analyze', json={'weights': {'baseline': -1}}).status_code, 422)
        missing = client.post('/api/analyze', json={'weights': {'lstm': 1}}).json()
        self.assertEqual(missing['central']['direction'], 'unavailable')

    def test_profile_persistence_uses_configured_database(self):
        client = TestClient(app)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'profiles.db')
            with patch.dict(os.environ, {'CIE_PROFILES_DB': path}):
                saved = client.put('/api/profiles/Test', json={'timeframe': '15m'})
                self.assertEqual(saved.status_code, 200)
                self.assertEqual(client.get('/api/profiles').json()['Test']['timeframe'], '15m')

    def test_unavailable_engine_and_invalid_image_remain_non_predictive(self):
        status = unavailable('llm', 'provider unavailable')
        self.assertEqual(status['status'], 'unavailable')
        self.assertIsNone(status['signal'])
        image = analyze_image('not-an-image')
        self.assertEqual(image['status'], 'unavailable')
        self.assertIsNone(image['signal'])


if __name__ == '__main__':
    unittest.main()
