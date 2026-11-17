"""Car-aero reductions: force R² stays signed, shear is one field, accuracy drops a zero truth."""

from __future__ import annotations

import math
import unittest

from aiphysics_eval.benchmark_eval_config import get_benchmark_config
from aiphysics_eval.holdout_and_score import summarize


def _case(
    cd_truth: float,
    cd_pred: float,
    cl_truth: float,
    cl_pred: float,
    cp: float,
    shear: tuple[float, float, float],
) -> dict:
    return {
        "global_values": {
            "cd": cd_truth,
            "cd_pred": cd_pred,
            "cl": cl_truth,
            "cl_pred": cl_pred,
        },
        "r2_values": {
            "Cp": cp,
            "wallShearStress_x": shear[0],
            "wallShearStress_y": shear[1],
            "wallShearStress_z": shear[2],
        },
        "field_metrics_by_metric": {},
    }


class CarAeroScoreTests(unittest.TestCase):
    def test_negative_force_r2_and_one_shear(self) -> None:
        cfg = get_benchmark_config("ahmedml-scarce")
        summary = summarize(
            [
                _case(1.0, 0.0, 2.0, 2.0, 1.0, (0.0, 0.3, 0.6)),
                _case(3.0, 0.0, 4.0, 4.0, 0.5, (0.6, 0.6, 0.6)),
            ],
            cfg,
        )
        columns = summary["columns"]
        self.assertAlmostEqual(columns["cdR2"], -4.0)
        self.assertLess(columns["cdR2"], 0.0)
        self.assertAlmostEqual(columns["clR2"], 1.0)
        self.assertAlmostEqual(columns["cpR2"], 0.75)
        self.assertAlmostEqual(columns["shearR2"], 0.45)
        self.assertAlmostEqual(columns["fieldR2"], 0.6)
        self.assertNotIn("wallShearStress_xR2", columns)
        self.assertAlmostEqual(summary["globalAvg"], 0.5)
        self.assertAlmostEqual(summary["nodalAvg"], 0.6)
        self.assertAlmostEqual(summary["combinedScore"], math.sqrt(0.5 * 0.6))
        labels = [line["label"] for line in summary["dossier"]]
        self.assertIn("Cd R²", labels)
        self.assertIn("Wall shear field R²", labels)
        self.assertEqual(labels.count("Wall shear field R²"), 1)
        self.assertTrue(cfg.source_protocol is not None)
        self.assertEqual(cfg.source_protocol.kind, "car-aero")

    def test_zero_truth_is_left_out_of_accuracy(self) -> None:
        cfg = get_benchmark_config("ahmedml-super-scarce")
        summary = summarize(
            [
                _case(0.0, 5.0, 2.0, 2.0, 0.4, (0.4, 0.4, 0.4)),
                _case(2.0, 2.0, 4.0, 4.0, 0.4, (0.4, 0.4, 0.4)),
            ],
            cfg,
        )
        self.assertAlmostEqual(summary["globalAvg"], 1.0)


if __name__ == "__main__":
    unittest.main()
