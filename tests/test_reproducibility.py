import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.backtest import load_csv, make_split, metrics
from scripts.make_demo import write_demo


class ReproducibilityTests(unittest.TestCase):
    def test_demo_reproducible_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = (Path(temp) / f"{name}.csv" for name in "ab")
            write_demo(a)
            write_demo(b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(len(load_csv(a, "Wave_Height_Significant")), 504)
            with self.assertRaises(FileExistsError):
                write_demo(a)

    def test_chronological_boundary_and_horizons(self):
        x, y, x_test, y_test = make_split(np.arange(100.0), lookback=8)
        self.assertEqual(y[-1, -1], 79)
        self.assertEqual(y_test[0, 0], 80)
        np.testing.assert_array_equal(y_test - x_test[:, -1:], np.tile([1, 3, 6], (len(x_test), 1)))
        self.assertEqual(x.shape[1], 8)

    def test_gap_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gapped.csv"
            path.write_text("time,wave\n2025-01-01T00:00,1\n2025-01-01T02:00,2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hourly"):
                load_csv(path, "wave")

    def test_per_horizon_metrics(self):
        pred = np.array([[1, 3, 5], [3, 1, 5]])
        actual = np.ones((2, 3))
        mae, rmse = metrics(pred, actual)
        np.testing.assert_allclose(mae, [1, 1, 4])
        np.testing.assert_allclose(rmse, [np.sqrt(2), np.sqrt(2), 4])


if __name__ == "__main__":
    unittest.main()
