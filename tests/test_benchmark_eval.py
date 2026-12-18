"""Unit tests for benchmark-aware BYOM scoring."""

from __future__ import annotations

import unittest

import numpy as np

from aiphysics_eval.benchmark_eval_config import (
    BENCHMARK_EVAL_CONFIG,
    expected_metric_names,
    get_benchmark_config,
)
from aiphysics_eval.holdout_and_score import (
    field_r2,
    find_case_mesh,
    principal_max_plane_stress,
    rel_l2_against_train_mean,
    relative_l1,
    rmse,
    score_case,
    score_mesh_fields,
)
from aiphysics_eval.benchmark_eval_config import FieldMetricConfig


class MetricFunctionTests(unittest.TestCase):
    def test_find_case_mesh_skips_appledouble_sidecar(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "case150"
            case.mkdir()
            sidecar = case / "._case_data.vtp"
            real = case / "case_data.vtp"
            sidecar.write_bytes(b"not a mesh")
            real.write_bytes(b"mesh")
            macosx = case / "__MACOSX" / "._case_data.vtp"
            macosx.parent.mkdir()
            macosx.write_bytes(b"not a mesh")
            self.assertEqual(find_case_mesh(case), real)

    def test_perfect_prediction(self) -> None:
        truth = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(field_r2(truth, truth), 1.0)
        self.assertAlmostEqual(relative_l1(truth, truth), 0.0)
        self.assertAlmostEqual(rmse(truth, truth), 0.0)

    def test_rel_l2_uses_train_mean_and_ignores_scale_of_the_field(self) -> None:
        truth = np.array([1100.0, 1000.0, 1150.0])
        train_mean = np.array([1050.0, 1050.0, 1050.0])
        self.assertAlmostEqual(
            rel_l2_against_train_mean(truth, truth, train_mean), 0.0
        )
        self.assertAlmostEqual(
            rel_l2_against_train_mean(truth, train_mean, train_mean), 1.0
        )


class BenchmarkCoverageTests(unittest.TestCase):
    _NAFEMS = ("S1 (global)", "Kt (global)", "S1 (nodal)")
    _NAFEMS_NO_KT = ("S1 (global)", "S1 (nodal)")
    EXPECTED = {
        "plate-with-hole": (
            "VM (global)",
            "Kt (global)",
            "VM (nodal)",
            "S1 (nodal)",
        ),
        "airfoil-2d": (
            "Cl (global)",
            "Cd (global)",
            "Cp (nodal)",
        ),
        "drivaerml": (
            "Cd (global)",
            "Cl (global)",
            "Mean Cp (nodal)",
            "Wall shear (nodal)",
        ),
        "openradioss-car": ("Displacement (nodal)",),
        "hiliftaeroml": (
            "Cd (global)",
            "Cl (global)",
            "Cm (global)",
            "Mean Cp (nodal)",
            "Wall shear (nodal)",
        ),
        "nafems-d1": _NAFEMS,
        "nafems-d2": _NAFEMS,
        "nafems-d3": _NAFEMS,
        "nafems-d4": _NAFEMS,
        "nafems-d5": _NAFEMS_NO_KT,
        "nafems-d6": _NAFEMS_NO_KT,
    }

    def test_all_benchmarks_registered(self) -> None:
        missing = set(self.EXPECTED.keys()) - set(BENCHMARK_EVAL_CONFIG.keys())
        self.assertEqual(missing, set())

    def test_metric_names_match_site_registry(self) -> None:
        for benchmark_id, names in self.EXPECTED.items():
            self.assertEqual(expected_metric_names(benchmark_id), names)


class ScoreCaseTests(unittest.TestCase):
    def test_plate_globals_and_field(self) -> None:
        cfg = get_benchmark_config("plate-with-hole")
        n = 8
        truth_field = np.linspace(100.0, 110.0, n)
        pred_field = truth_field + 0.5
        # Plane-stress tensor → derived S1 (no native principal on mesh).
        sxx = np.linspace(90.0, 100.0, n)
        syy = np.linspace(10.0, 12.0, n)
        sxy = np.linspace(1.0, 2.0, n)
        mesh = type(
            "Mesh",
            (),
            {
                "point_data": {
                    "S_Mises": truth_field,
                    "S_Mises_pred": pred_field,
                    "S_xx": sxx,
                    "S_yy": syy,
                    "S_xy": sxy,
                    "S_xx_pred": sxx + 0.25,
                    "S_yy_pred": syy + 0.1,
                    "S_xy_pred": sxy + 0.05,
                },
                "cell_data": {},
            },
        )()

        scored = score_case(
            case_id="case0_test",
            split="test",
            parameters={"hole_diameter": 10.0},
            truth_globals={
                "max_von_mises_mpa": 110.0,
                "stress_concentration_factor": 2.5,
            },
            pred_globals={
                "max_von_mises_mpa": 109.0,
                "stress_concentration_factor": 2.4,
            },
            mesh=mesh,
            cfg=cfg,
            output_point_fields=("S_Mises", "S_xx", "S_yy", "S_xy"),
        )

        self.assertIn("max_von_mises_mpa_pred", scored["global_values"])
        self.assertIn("S_Mises", scored["r2_values"])
        self.assertIn("VM (nodal)", scored["field_metrics_by_metric"])
        self.assertIn("relative_l1", scored["field_metrics_by_metric"]["VM (nodal)"])
        self.assertIn("S1", scored["r2_values"])
        s1 = scored["field_metrics_by_metric"]["S1 (nodal)"]
        self.assertEqual(s1["s1_source"], "derived_tensor")
        for key in ("mae", "me", "rmse", "ae_in_peak", "ae_at_peak"):
            self.assertIsInstance(s1[key], float)

    def test_plate_s1_prefers_native_principal(self) -> None:
        cfg = get_benchmark_config("plate-with-hole")
        n = 6
        s1 = np.linspace(20.0, 30.0, n)
        mesh = type(
            "Mesh",
            (),
            {
                "point_data": {
                    "S_Mises": s1,
                    "S_Mises_pred": s1 + 0.1,
                    "S_Principal_Max": s1,
                    "S_Principal_Max_pred": s1 + 0.2,
                },
                "cell_data": {},
            },
        )()
        scored = score_case(
            case_id="case1_test",
            split="test",
            parameters={"hole_diameter": 12.0},
            truth_globals={
                "max_von_mises_mpa": 30.0,
                "stress_concentration_factor": 2.0,
            },
            pred_globals={
                "max_von_mises_mpa": 29.5,
                "stress_concentration_factor": 1.95,
            },
            mesh=mesh,
            cfg=cfg,
            output_point_fields=("S_Mises", "S_Principal_Max"),
        )
        self.assertEqual(
            scored["field_metrics_by_metric"]["S1 (nodal)"]["s1_source"],
            "S_Principal_Max",
        )

    def test_plate_s1_pred_scores_derived_truth_and_not_von_mises(self) -> None:
        """Solid holdout stores S_xx/S_yy/S_xy. A plugin that writes S1_pred fills the S1 suite."""
        cfg = get_benchmark_config("plate-with-hole")
        n = 8
        sxx = np.linspace(90.0, 120.0, n)
        syy = np.linspace(10.0, 20.0, n)
        sxy = np.linspace(1.0, 4.0, n)
        truth_s1 = principal_max_plane_stress(sxx, syy, sxy)
        mesh = type(
            "Mesh",
            (),
            {
                "point_data": {
                    "S_Mises": truth_s1 + 5.0,
                    "S_xx": sxx,
                    "S_yy": syy,
                    "S_xy": sxy,
                    "S1_pred": truth_s1 + 0.4,
                },
                "cell_data": {},
            },
        )()
        scored = score_case(
            case_id="case0_test",
            split="test",
            parameters={"hole_diameter": 10.0},
            truth_globals={
                "max_von_mises_mpa": 40.0,
                "stress_concentration_factor": 2.5,
            },
            pred_globals={"stress_concentration_factor": 2.4},
            mesh=mesh,
            cfg=cfg,
            output_point_fields=("S1",),
        )
        s1 = scored["field_metrics_by_metric"]["S1 (nodal)"]
        self.assertEqual(s1["s1_source"], "S1")
        self.assertIn("S1", scored["r2_values"])
        self.assertNotIn("S_Mises", scored["r2_values"])
        self.assertNotIn("VM (nodal)", scored["field_metrics_by_metric"])
        self.assertIn("stress_concentration_factor_pred", scored["global_values"])
        for key in ("mae", "me", "rmse", "ae_in_peak", "ae_at_peak"):
            self.assertIsInstance(s1[key], float)

    def test_nafems_principal_pred_fills_peak_suite(self) -> None:
        cfg = get_benchmark_config("nafems-d1")
        n = 6
        s1 = np.linspace(80.0, 140.0, n)
        mesh = type(
            "Mesh",
            (),
            {
                "point_data": {
                    "S_Principal_Max": s1,
                    "S_Principal_Max_pred": s1 + 1.0,
                },
                "cell_data": {},
            },
        )()
        scored = score_case(
            case_id="case0_test",
            split="test",
            parameters={"d_mm": 20.0},
            truth_globals={"peak_S1_MPa": 140.0, "Ktn_measured": 2.1},
            pred_globals={"peak_S1_MPa": 141.0, "Ktn_measured": 2.0},
            mesh=mesh,
            cfg=cfg,
            output_point_fields=("S_Principal_Max",),
        )
        self.assertEqual(
            scored["field_metrics_by_metric"]["S1 (nodal)"]["s1_source"],
            "S_Principal_Max",
        )
        self.assertIn("Ktn_measured_pred", scored["global_values"])
        self.assertNotIn("Kt (global)", expected_metric_names("nafems-d6"))
        self.assertIn("Kt (global)", expected_metric_names("nafems-d1"))

    def test_wall_shear_vector_components(self) -> None:
        cfg = get_benchmark_config("drivaerml")
        field_cfg = cfg.field_metrics[1]
        n = 16
        truth = np.stack(
            [np.linspace(0.1, 0.2, n), np.linspace(0.2, 0.3, n), np.linspace(0.3, 0.4, n)],
            axis=1,
        )
        pred = truth * 0.98
        mesh = type("Mesh", (), {"point_data": {
            "wallShearStressMeanTrim": truth,
            "wallShearStressMeanTrim_pred": pred,
        }})()

        r2_values, andre = score_mesh_fields(mesh, field_cfg, ("wallShearStressMeanTrim",))
        self.assertEqual(
            set(r2_values.keys()),
            {
                "wallShearStressMeanTrim_0",
                "wallShearStressMeanTrim_1",
                "wallShearStressMeanTrim_2",
            },
        )
        self.assertIsNotNone(andre["relative_l1"])
        self.assertIsNotNone(andre["rmse"])

    def test_displacement_prefix_timesteps(self) -> None:
        field_cfg = FieldMetricConfig(
            metric_name="Displacement (nodal)",
            truth_field_prefix="displacement_",
            r2_field_key_prefix="displacement_",
            per_case_aggregate="median",
        )
        n = 10
        mesh_data = {}
        for t in ("t0.000", "t0.005"):
            key = f"displacement_{t}"
            truth = np.random.default_rng(0).random((n, 3))
            mesh_data[key] = truth
            mesh_data[f"{key}_pred"] = truth + 0.01
        mesh = type("Mesh", (), {"point_data": mesh_data})()

        r2_values, andre = score_mesh_fields(mesh, field_cfg, ("displacement",))
        self.assertGreaterEqual(len(r2_values), 6)
        self.assertIsNotNone(andre["relative_l1"])
        self.assertIsNotNone(andre["rmse"])

    def test_full_mesh_packs_share_the_density_score(self) -> None:
        from aiphysics_eval.benchmark_eval_config import get_benchmark_config
        from aiphysics_eval.holdout_and_score import HOLDOUT_KEY_BY_BENCHMARK

        base = get_benchmark_config("mixingtank-scenario-holdout")
        expected_keys = {
            "mixingtank-full-mesh-same-steps": "mixingtank/full-mesh-same-steps-holdout-v1.tar.gz",
            "mixingtank-full-mesh-dt02": "mixingtank/full-mesh-dt02-holdout-v1.tar.gz",
        }
        for benchmark_id, holdout_key in expected_keys.items():
            cfg = get_benchmark_config(benchmark_id)
            self.assertEqual(cfg.holdout_splits, base.holdout_splits)
            self.assertEqual(cfg.parameter_keys, base.parameter_keys)
            self.assertEqual(cfg.scalar_metrics, base.scalar_metrics)
            self.assertEqual(
                tuple(m.metric_name for m in cfg.field_metrics),
                tuple(m.metric_name for m in base.field_metrics),
            )
            self.assertEqual(HOLDOUT_KEY_BY_BENCHMARK[benchmark_id], holdout_key)


if __name__ == "__main__":
    unittest.main()
