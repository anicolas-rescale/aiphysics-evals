"""NING mixing-tank BYOM.

The plugin calls the bundled ``ROM.predict``. That call applies the stored
registration blend, the mass law, and the DeepONet density bounds. The eval
runner then scores unweighted rel-L2 against the mean training field.

Layout, next to this plugin directory:

    rom/predict.py
    rom/data/meta.json
    rom/data/pod_data.npz
    rom/models/<the one model file>
    model_name.txt          # deeponet | pod_ann_v6 | pod_dlrom_v7 | pod_gp

Do not put ``data/cfd_reference.npz`` in the archive. That file is the
self-check answer key.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from aiphysics_eval.byom_contract import (
    AIPhysicsModel,
    CustomInferenceResult,
    OutputSpec,
    ParameterSpec,
)


class MixingTankROM(AIPhysicsModel):
    def __init__(self, artifacts_dir: Path) -> None:
        super().__init__(artifacts_dir)
        root = Path(artifacts_dir).resolve().parent
        rom_dir = root / "rom"
        name_path = root / "model_name.txt"
        if not name_path.is_file():
            name_path = Path(artifacts_dir) / "model_name.txt"
        self.model_name = name_path.read_text(encoding="utf-8").strip()
        if str(rom_dir) not in sys.path:
            sys.path.insert(0, str(rom_dir))
        from predict import ROM

        self.rom = ROM(root=str(rom_dir))
        self._nodes = np.asarray(self.rom.nodes("sub"), dtype=np.float64)
        self._by_mu: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def describe_parameters(self) -> list[ParameterSpec]:
        return [
            ParameterSpec("mu", 0.55),
            ParameterSpec("t", 1.0),
        ]

    def describe_outputs(self) -> OutputSpec:
        return OutputSpec(point_fields=["density"])

    def run_inference(self, mesh, parameters: dict[str, float]) -> CustomInferenceResult:
        mu = float(parameters["mu"])
        t = float(parameters["t"])
        times, series = self._series(mu)
        field = _density_at_time(times, series, t)
        points = np.asarray(mesh.points, dtype=np.float64)
        if points.shape != self._nodes.shape or not np.allclose(points, self._nodes, atol=1e-5):
            raise ValueError(
                f"Holdout mesh is not the 4,096-node subsample in ROM order "
                f"(mesh {points.shape}, rom {self._nodes.shape})"
            )
        mesh.point_data["density_pred"] = np.asarray(field, dtype=np.float64)
        return CustomInferenceResult(mesh=mesh)

    def _series(self, mu: float) -> tuple[np.ndarray, np.ndarray]:
        """Full density series at this proportion, computed once.

        ``predict`` applies registration, the mass law, and the density bounds.
        """
        cached = self._by_mu.get(mu)
        if cached is not None:
            return cached
        times, rho = self.rom.predict(self.model_name, mu, mesh="sub", register=True)
        series = (
            np.asarray(times, dtype=np.float64),
            np.asarray(rho, dtype=np.float64),
        )
        self._by_mu[mu] = series
        return series


def _density_at_time(times: np.ndarray, series: np.ndarray, t: float) -> np.ndarray:
    """One frame. POD times land on the case. DeepONet frames are interpolated."""
    gap = np.abs(times - t)
    nearest = int(np.argmin(gap))
    if float(gap[nearest]) <= 1e-3:
        return series[nearest]
    hi = int(np.searchsorted(times, t))
    lo = max(0, hi - 1)
    hi = min(len(times) - 1, max(hi, lo))
    if lo == hi:
        return series[lo]
    span = float(times[hi] - times[lo])
    weight = 0.0 if span == 0 else (t - float(times[lo])) / span
    return (1.0 - weight) * series[lo] + weight * series[hi]
