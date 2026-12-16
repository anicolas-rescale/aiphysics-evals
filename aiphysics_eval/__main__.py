"""CLI: hydrate BYOM → download holdout → infer → write eval outputs."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from aiphysics_eval.benchmark_eval_config import (
    expected_metric_names,
    get_benchmark_config,
)
from aiphysics_eval.holdout_and_score import (
    download_holdout,
    find_case_mesh,
    load_holdout_cases,
    load_mesh,
    score_case,
    summarize,
    write_rescale_style_outputs,
)
from aiphysics_eval.load_byom import instantiate_byom
from aiphysics_eval.param_count import count_model_parameters, format_parameter_count

def _case_has_score(item: dict[str, Any]) -> bool:
    if item.get("r2_values") or item.get("field_metrics_by_metric"):
        return True
    return bool(item.get("global_values"))


def _json_ready(value: Any) -> Any:
    """Drop NaN and Infinity so summary.json is strict JSON the site can parse."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("aiphysics_eval")


def _training_time_from_submission(meta: dict) -> int | None:
    raw = meta.get("trainingTimeSeconds")
    if raw is None:
        return None
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _training_hardware_from_submission(meta: dict) -> tuple[str | None, str | None, str | None]:
    summary = meta.get("trainingHardwareSummary")
    details = meta.get("trainingHardwareDetails")
    legacy = meta.get("trainingHardwareDescription") or meta.get("trainingHardware")

    summary_text = str(summary).strip() if summary is not None else None
    details_text = str(details).strip() if details is not None else None
    legacy_text = str(legacy).strip() if legacy is not None else None

    if summary_text:
        return summary_text or None, details_text or None, legacy_text

    if legacy_text:
        return None, None, legacy_text

    return None, None, None


def _architecture_summary_from_submission(meta: dict) -> str | None:
    raw = meta.get("architectureSummary") or meta.get("notes")
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def _hyperparameters_from_submission(meta: dict) -> dict | None:
    raw = meta.get("hyperparameters")
    if isinstance(raw, dict) and raw:
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed:
                return parsed
        except json.JSONDecodeError:
            return {"notes": raw.strip()}
    return None


def _find_submission_root(path: Path) -> Path:
    """Accept either the submission root or a parent containing submission.json."""
    if (path / "submission.json").is_file():
        return path
    hits = list(path.rglob("submission.json"))
    if not hits:
        raise FileNotFoundError(f"No submission.json under {path}")
    return hits[0].parent


def _default_parameters(cfg, case: dict) -> dict[str, float]:
    params = dict(case.get("parameters") or {})
    if params:
        return params
    if cfg.benchmark_id == "plate-with-hole":
        return {"hole_diameter": 10.0}
    if cfg.benchmark_id.startswith("nafems-"):
        return {"d_mm": 100.0}
    return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AIPhysics BYOM holdout eval")
    parser.add_argument(
        "--submission",
        required=True,
        help="Path to unpacked user submission (contains submission.json + plugin/)",
    )
    parser.add_argument(
        "--out",
        default="results",
        help="Output directory for evaluation JSON + summary",
    )
    parser.add_argument(
        "--holdout-cache",
        default="holdout-cache",
        help="Where to download/extract holdout",
    )
    parser.add_argument(
        "--skip-s3",
        action="store_true",
        help="Use existing --holdout-cache/extracted instead of downloading",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    logging.getLogger().addHandler(file_handler)

    try:
        submission_root = _find_submission_root(Path(args.submission).resolve())
        meta = json.loads((submission_root / "submission.json").read_text(encoding="utf-8"))
        benchmark_id = (
            os.environ.get("AIPHYSICS_BENCHMARK_ID") or meta.get("benchmarkId") or ""
        ).strip()
        if not benchmark_id:
            raise ValueError("benchmarkId missing from submission.json and env")

        cfg = get_benchmark_config(benchmark_id)
        plugin_rel = meta.get("pluginDir", "plugin")
        plugin_dir = submission_root / plugin_rel
        logger.info("benchmarkId=%s plugin=%s", benchmark_id, plugin_dir)

        model = instantiate_byom(plugin_dir)
        outs = model.describe_outputs()
        output_point_fields = tuple(outs.point_fields)
        param_count = count_model_parameters(model)
        logger.info(
            "BYOM loaded: %s params=%s point_fields=%s globals=%s parameter_count=%s",
            type(model).__name__,
            [p.name for p in model.describe_parameters()],
            outs.point_fields,
            outs.global_outputs,
            format_parameter_count(param_count) or "n/a",
        )

        holdout_cache = Path(args.holdout_cache).resolve()
        if args.skip_s3:
            holdout_root = holdout_cache / "extracted"
            children = (
                [p for p in holdout_root.iterdir() if p.is_dir()]
                if holdout_root.is_dir()
                else []
            )
            holdout_root = children[0] if len(children) == 1 else holdout_root
        else:
            holdout_root = download_holdout(benchmark_id, holdout_cache)

        allowed_splits = {s.lower() for s in cfg.holdout_splits}
        cases = [
            case
            for case in load_holdout_cases(holdout_root, benchmark_id)
            if case["split"].lower() in allowed_splits
        ]
        logger.info("Holdout cases: %d under %s", len(cases), holdout_root)
        if not cases:
            raise RuntimeError("No holdout cases found")

        scored = []
        for case in cases:
            case_id = case["case_id"]
            logger.info("Inferring %s (%s)", case_id, case["split"])
            mesh_path = find_case_mesh(case["case_dir"])
            mesh = load_mesh(mesh_path) if mesh_path else None
            if mesh is None and model.requires_mesh:
                import numpy as np
                import pyvista as pv

                logger.warning("No mesh in %s, using Sphere fallback", case["case_dir"])
                mesh = pv.Sphere()
                mesh.point_data["S_Mises"] = np.zeros(mesh.n_points)

            params = _default_parameters(cfg, case)
            result = model.run_inference(mesh, params)
            eval_mesh = result.mesh if result.mesh is not None else mesh
            pred_globals = dict(result.global_outputs or {})

            item = score_case(
                case_id=case_id,
                split=case["split"],
                parameters=params,
                truth_globals=case["truth_globals"],
                pred_globals=pred_globals,
                mesh=eval_mesh,
                cfg=cfg,
                output_point_fields=output_point_fields,
            )
            scored.append(item)
            logger.info(
                "  globals=%s r2_keys=%d field_metrics=%s",
                pred_globals,
                len(item.get("r2_values", {})),
                list(item.get("field_metrics_by_metric", {}).keys()),
            )

        if not any(_case_has_score(item) for item in scored):
            raise RuntimeError(
                "No holdout case produced a score. "
                "Refusing to write an empty summary."
            )

        write_rescale_style_outputs(out_dir, scored)
        summary = summarize(scored, cfg)
        summary["benchmarkId"] = benchmark_id
        summary["submission"] = meta
        summary["parameterCount"] = param_count
        summary["parameterCountLabel"] = format_parameter_count(param_count)
        training_time = _training_time_from_submission(meta)
        if training_time is not None:
            summary["trainingTimeSeconds"] = training_time
        training_hardware = _training_hardware_from_submission(meta)
        hw_summary, hw_details, hw_legacy = training_hardware
        if hw_summary:
            summary["trainingHardwareSummary"] = hw_summary
        if hw_details:
            summary["trainingHardwareDetails"] = hw_details
        if hw_legacy:
            summary["trainingHardwareDescription"] = hw_legacy
        architecture_summary = _architecture_summary_from_submission(meta)
        if architecture_summary is not None:
            summary["architectureSummary"] = architecture_summary
        hyperparameters = _hyperparameters_from_submission(meta)
        if hyperparameters is not None:
            summary["hyperparameters"] = hyperparameters
            # Keep a copy under submission for ingest fallbacks
            if isinstance(summary.get("submission"), dict):
                summary["submission"]["hyperparameters"] = hyperparameters
        summary["expected_metric_names"] = list(expected_metric_names(benchmark_id))
        (out_dir / "summary.json").write_text(
            json.dumps(_json_ready(summary), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        logger.info(
            "Done. cases=%s mean_r2=%s mean_rel_l1=%s mean_rmse=%s",
            summary["case_count"],
            summary.get("mean_field_r2"),
            summary.get("mean_field_relative_l1"),
            summary.get("mean_field_rmse"),
        )
        return 0
    except Exception:
        logger.error("Eval failed:\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
