"""Run from cardio with python -B test_offline.py. Synthetic inputs only."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from predict import predict_report, predict_signal


@patch('urllib.request.urlopen', side_effect=AssertionError('Offline only'))
class OfflineTests(unittest.TestCase):
    def test_report(self, network):
        score = predict_report('Example text')
        self.assertTrue(0 <= score <= 1)
        self.assertEqual(score, predict_report(' EXAMPLE   text '))

    def test_blank(self, network):
        with self.assertRaises(ValueError):
            predict_report('   ')

    def test_waveform(self, network):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'synthetic.dat'
            np.arange(12000, dtype='<i2').tofile(path)
            score = predict_signal(path)
            self.assertTrue(0 <= score <= 1)
            self.assertEqual(score, predict_signal(path))

    def test_truncated_signal(self, network):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'short.dat'
            path.write_bytes(bytes(12))
            with self.assertRaises(ValueError):
                predict_signal(path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
