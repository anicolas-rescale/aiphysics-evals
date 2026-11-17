#!/usr/bin/env python3
"""Cross-check BYOM eval config against site benchmark registry metric labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from aiphysics_eval.benchmark_eval_config import (  # noqa: E402
    BENCHMARK_EVAL_CONFIG,
    expected_metric_names,
)

# Keep in sync with lib/benchmarks/benchmark-registry.ts + metric-acronyms.ts
_NAFEMS_METRICS = ("S1 (global)", "Kt (global)", "S1 (nodal)")
_NAFEMS_NO_KT = ("S1 (global)", "S1 (nodal)")

SITE_EXPECTED: dict[str, tuple[str, ...]] = {
    "plate-with-hole": ("VM (global)", "Kt (global)", "VM (nodal)", "S1 (nodal)"),
    "airfoil-2d": ("Cl (global)", "Cd (global)", "Cp (nodal)"),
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
    "nafems-d1": _NAFEMS_METRICS,
    "nafems-d2": _NAFEMS_METRICS,
    "nafems-d3": _NAFEMS_METRICS,
    "nafems-d4": _NAFEMS_METRICS,
    "nafems-d5": _NAFEMS_NO_KT,
    "nafems-d6": _NAFEMS_NO_KT,
    "airfrans-full": (
        "Cl (global)",
        "Cd (global)",
        "pressure",
        "Ux",
        "Uy",
        "nu_t",
    ),
    "airfrans-scarce": (
        "Cl (global)",
        "Cd (global)",
        "pressure",
        "Ux",
        "Uy",
        "nu_t",
    ),
    "airfrans-aoa": (
        "Cl (global)",
        "Cd (global)",
        "pressure",
        "Ux",
        "Uy",
        "nu_t",
    ),
    "airfrans-reynolds": (
        "Cl (global)",
        "Cd (global)",
        "pressure",
        "Ux",
        "Uy",
        "nu_t",
    ),
    "vki-ls59-labeled": (
        "Q (global)",
        "power (global)",
        "Pr (global)",
        "Tr (global)",
        "eth_is (global)",
        "angle_out (global)",
        "nut",
        "mach",
        "ro",
        "rou",
        "rov",
        "roe",
    ),
    "rotor37-physicsnemo": (
        "Massflow (global)",
        "Compression_ratio (global)",
        "Efficiency (global)",
        "Density",
        "Pressure",
        "Temperature",
    ),
}


def main() -> int:
    errors: list[str] = []
    report: dict[str, object] = {}

    for benchmark_id, site_metrics in SITE_EXPECTED.items():
        if benchmark_id not in BENCHMARK_EVAL_CONFIG:
            errors.append(f"missing config for {benchmark_id}")
            continue
        eval_metrics = expected_metric_names(benchmark_id)
        if eval_metrics != site_metrics:
            errors.append(
                f"{benchmark_id}: eval={eval_metrics} site={site_metrics}"
            )
        report[benchmark_id] = {
            "metrics": eval_metrics,
            "holdout_splits": list(BENCHMARK_EVAL_CONFIG[benchmark_id].holdout_splits),
            "scalar_count": len(BENCHMARK_EVAL_CONFIG[benchmark_id].scalar_metrics),
            "field_count": len(BENCHMARK_EVAL_CONFIG[benchmark_id].field_metrics),
        }

    print(json.dumps({"benchmarks": report, "ok": not errors}, indent=2))
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
