"""BYOM plugin for Plate-with-Hole (AIPhysics eval pilot).

This is *not* a wrapped TwoStreamTransformer. Native Rescale architectures
(TST / DoMINO / MGN / Transolver) should keep submitting ``*_local_inference.tgz``.

BYOM is for models outside the built-in architectures. This plugin implements
the ``RescaleCustomModel`` contract with the same I/O the plate benchmark scores:

- parameter: ``hole_diameter`` (mm)
- globals: ``max_von_mises_mpa``, ``stress_concentration_factor``
- point field: ``S_Mises`` (constant field = peak; enough to exercise nodal R² plumbing)

The predictor is the Peterson analytical Kt model (same formulas as the site's
analytical baseline). That makes scores deterministic for pipeline smoke tests.
Swap ``run_inference`` for a real external model later without changing the
upload shape.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aiphysics_eval.byom_contract import (
    CustomInferenceResult,
    OutputSpec,
    ParameterSpec,
    RescaleCustomModel,
)

PLATE_WIDTH_MM = 50.0
APPLIED_REMOTE_STRESS_MPA = 10.0


def _load_peterson_coeffs(artifacts_dir: Path) -> tuple[float, float, float, float]:
    """Optional coeffs.json next to the plugin; else website analytical defaults."""
    import json

    path = artifacts_dir / "coeffs.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return (
            float(data["c0"]),
            float(data["c1"]),
            float(data["c2"]),
            float(data["c3"]),
        )
    return (3.0, -3.13, 3.66, -1.53)


def analytical_kt(d_over_w: float, coeffs: tuple[float, float, float, float]) -> float:
    c0, c1, c2, c3 = coeffs
    r = d_over_w
    return c0 + c1 * r + c2 * r * r + c3 * r * r * r


class PlateHoleAnalyticalByom(RescaleCustomModel):
    """Mesh-based BYOM: hole_diameter → peak VM + Kt + constant S_Mises field."""

    requires_mesh = True

    def __init__(self, artifacts_dir: Path) -> None:
        super().__init__(artifacts_dir)
        self._coeffs = _load_peterson_coeffs(self.artifacts_dir)

    def describe_parameters(self) -> list[ParameterSpec]:
        return [ParameterSpec(name="hole_diameter", default=10.0)]

    def describe_outputs(self) -> OutputSpec:
        return OutputSpec(
            point_fields=["S_Mises"],
            global_outputs=["max_von_mises_mpa", "stress_concentration_factor"],
        )

    def run_inference(self, mesh, parameters: dict[str, float]) -> CustomInferenceResult:
        hole = float(parameters.get("hole_diameter", 10.0))
        width = PLATE_WIDTH_MM
        applied = APPLIED_REMOTE_STRESS_MPA
        sigma_nom = applied * (width / (width - hole))
        kt = analytical_kt(hole / width, self._coeffs)
        max_vm = kt * sigma_nom

        # Constant field at peak, exercises nodal scoring; not a real stress map.
        n_points = int(mesh.n_points)
        mesh["S_Mises_pred"] = np.full(n_points, max_vm, dtype=np.float64)

        return CustomInferenceResult(
            mesh=mesh,
            global_outputs={
                "max_von_mises_mpa": float(max_vm),
                "stress_concentration_factor": float(kt),
            },
        )
