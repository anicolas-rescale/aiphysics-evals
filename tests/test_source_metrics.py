"""Hand-checked AirfRANS and PLAID reductions."""

from __future__ import annotations

import math
import unittest

import numpy as np

from aiphysics_eval.source_metrics import (
    case_field_ratio,
    field_rrmse,
    masked_mse,
    scalar_rrmse,
    spearman,
    total_error,
)


class SourceMetricTests(unittest.TestCase):
    def test_spearman_perfect_and_reversed(self) -> None:
        truth = np.array([1.0, 2.0, 4.0, 8.0])
        self.assertAlmostEqual(spearman(truth, truth * 3), 1.0)
        self.assertAlmostEqual(spearman(truth, -truth), -1.0)

    def test_scalar_rrmse(self) -> None:
        truth = np.array([2.0, 4.0])
        pred = np.array([2.2, 4.0])
        # relative errors 0.1 and 0. RMS = sqrt(0.005)
        self.assertAlmostEqual(scalar_rrmse(truth, pred), math.sqrt(0.005))

    def test_field_rrmse_uses_peak(self) -> None:
        truth = np.array([0.0, 10.0])
        pred = np.array([1.0, 10.0])
        # mean square error = 0.5, peak = 10, ratio = 0.005
        self.assertAlmostEqual(case_field_ratio(truth, pred), 0.005)
        self.assertAlmostEqual(field_rrmse([0.005, 0.005]), math.sqrt(0.005))

    def test_total_error_is_the_unweighted_mean(self) -> None:
        self.assertAlmostEqual(total_error([0.2, 0.4, float("nan")]), 0.3)

    def test_masked_mse_splits_surface_and_volume(self) -> None:
        truth = np.array([1.0, 1.0, 3.0])
        pred = np.array([1.0, 2.0, 3.0])
        surface = np.array([True, False, False])
        self.assertAlmostEqual(masked_mse(truth, pred, surface), 0.0)
        self.assertAlmostEqual(masked_mse(truth, pred, ~surface), 0.5)


if __name__ == "__main__":
    unittest.main()
