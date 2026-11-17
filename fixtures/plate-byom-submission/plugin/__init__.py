"""Plate-with-hole BYOM pilot (Peterson analytical surrogate).

Import path works both inside the eval runner Docker job and locally:
``from aiphysics_eval.byom_contract import ...``.
"""

from __future__ import annotations

import json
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


def _load_coeffs(artifacts_dir: Path) -> tuple[float, float, float, float]:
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
    requires_mesh = True

    def __init__(self, artifacts_dir: Path) -> None:
        super().__init__(artifacts_dir)
        self._coeffs = _load_coeffs(self.artifacts_dir)

    def describe_parameters(self) -> list[ParameterSpec]:
        return [ParameterSpec(name="hole_diameter", default=10.0)]

    def describe_outputs(self) -> OutputSpec:
        return OutputSpec(
            point_fields=["S1"],
            global_outputs=["stress_concentration_factor"],
        )

    def run_inference(self, mesh, parameters: dict[str, float]) -> CustomInferenceResult:
        hole = float(parameters.get("hole_diameter", 10.0))
        sigma_nom = APPLIED_REMOTE_STRESS_MPA * (
            PLATE_WIDTH_MM / (PLATE_WIDTH_MM - hole)
        )
        kt = analytical_kt(hole / PLATE_WIDTH_MM, self._coeffs)
        max_vm = kt * sigma_nom
        n_points = int(getattr(mesh, "n_points", 0) or 0)
        if n_points <= 0:
            n_points = 1
        # Published Solid columns score max principal stress, derived from the
        # holdout tensor. This analytical stub writes that field directly.
        mesh["S1_pred"] = np.full(n_points, max_vm, dtype=np.float64)
        return CustomInferenceResult(
            mesh=mesh,
            global_outputs={
                "stress_concentration_factor": float(kt),
            },
        )
