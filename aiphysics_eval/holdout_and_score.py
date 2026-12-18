"""Holdout download + scoring helpers (Rescale-compatible + Andre field metrics)."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import numpy as np

from aiphysics_eval.benchmark_eval_config import (
    BenchmarkEvalConfig,
    FieldMetricConfig,
    get_benchmark_config,
    is_plate_s1_benchmark,
)
from aiphysics_eval.source_metrics import (
    case_field_ratio,
    field_rrmse,
    masked_mse,
    mean_accuracy,
    relative_error_stats,
    scalar_mae,
    scalar_r2,
    scalar_rrmse,
    spearman,
    total_error,
)

logger = logging.getLogger(__name__)

# The bucket is private and is not named in this repository. The evaluation
# workspace injects it when the job starts. --skip-s3 uses a local extract.
HOLDOUT_BUCKET = os.environ.get("AIPHYSICS_HOLDOUT_BUCKET", "").strip()
HOLDOUT_KEY_BY_BENCHMARK = {
    "plate-with-hole": "plate-with-hole/holdout-v1.tar.zst",
    "airfoil-2d": "airfoil-2d/holdout-v1.tar.zst",
    "openradioss-car": "openradioss-car/holdout-v1.tar.zst",
    "drivaerml": "drivaerml/holdout-v1.tar.zst",
    "nafems-d1": "nafems-d1/holdout-v1.tar.zst",
    "nafems-d2": "nafems-d2/holdout-v1.tar.zst",
    "nafems-d3": "nafems-d3/holdout-v1.tar.zst",
    "nafems-d4": "nafems-d4/holdout-v1.tar.zst",
    "nafems-d5": "nafems-d5/holdout-v1.tar.zst",
    "nafems-d6": "nafems-d6/holdout-v1.tar.zst",
    "hiliftaeroml": "hiliftaeroml/holdout-v1.tar.zst",
    "airfrans-full": "airfrans-full/holdout-v1.tar.zst",
    "airfrans-scarce": "airfrans-scarce/holdout-v1.tar.zst",
    "airfrans-aoa": "airfrans-aoa/holdout-v1.tar.zst",
    "airfrans-reynolds": "airfrans-reynolds/holdout-v1.tar.zst",
    "vki-ls59-labeled": "vki-ls59/holdout-v1.tar.zst",
    "vki-ls59-train-8": "vki-ls59/holdout-v1.tar.zst",
    "vki-ls59-train-16": "vki-ls59/holdout-v1.tar.zst",
    "vki-ls59-train-32": "vki-ls59/holdout-v1.tar.zst",
    "vki-ls59-train-64": "vki-ls59/holdout-v1.tar.zst",
    "vki-ls59-train-125": "vki-ls59/holdout-v1.tar.zst",
    "vki-ls59-train-250": "vki-ls59/holdout-v1.tar.zst",
    "vki-ls59-train-500": "vki-ls59/holdout-v1.tar.zst",
    "rotor37-physicsnemo": "rotor37/holdout-v1.tar.zst",
    "rotor37-train-8": "rotor37/holdout-v1.tar.zst",
    "rotor37-train-16": "rotor37/holdout-v1.tar.zst",
    "rotor37-train-32": "rotor37/holdout-v1.tar.zst",
    "rotor37-train-64": "rotor37/holdout-v1.tar.zst",
    "rotor37-train-125": "rotor37/holdout-v1.tar.zst",
    "rotor37-train-250": "rotor37/holdout-v1.tar.zst",
    "rotor37-train-500": "rotor37/holdout-v1.tar.zst",
    "ahmedml-scarce": "ahmedml/holdout-v1.tar.zst",
    "ahmedml-super-scarce": "ahmedml/holdout-v1.tar.zst",
    "windsorml-scarce": "windsorml/holdout-v1.tar.zst",
    "windsorml-super-scarce": "windsorml/holdout-v1.tar.zst",
    "blendednet-geometry-holdout": "blendednet/holdout-v1.tar.zst",
    "blendednet-super-scarce": "blendednet/holdout-v1.tar.zst",
    "mixingtank-scenario-holdout": "mixingtank/holdout-v1.tar.zst",
    "mixingtank-full-mesh-same-steps": "mixingtank/full-mesh-same-steps-holdout-v1.tar.gz",
    "mixingtank-full-mesh-dt02": "mixingtank/full-mesh-dt02-holdout-v1.tar.gz",
}


def download_holdout(benchmark_id: str, dest_dir: Path) -> Path:
    key = HOLDOUT_KEY_BY_BENCHMARK.get(benchmark_id)
    if not key:
        raise ValueError(f"Unknown benchmarkId: {benchmark_id}")
    if not HOLDOUT_BUCKET:
        raise RuntimeError(
            "AIPHYSICS_HOLDOUT_BUCKET is not set. Holdout archives are private "
            "and are not in this repository. Set the bucket in the job "
            "environment, or rerun with --skip-s3 and a local extract."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / Path(key).name
    region = os.environ.get("AWS_DEFAULT_REGION", "us-east-2")
    uri = f"s3://{HOLDOUT_BUCKET}/{key}"
    logger.info("Downloading holdout %s → %s", uri, archive)
    subprocess.run(
        ["aws", "s3", "cp", uri, str(archive), "--region", region],
        check=True,
    )

    extract_root = dest_dir / "extracted"
    extract_root.mkdir(parents=True, exist_ok=True)
    _extract_archive(archive, extract_root)
    children = [p for p in extract_root.iterdir() if p.is_dir()]
    if len(children) == 1:
        return children[0]
    return extract_root


def _extract_archive(archive: Path, dest: Path) -> None:
    name = archive.name
    if name.endswith(".tar.zst") or name.endswith(".tzst"):
        try:
            proc = subprocess.Popen(
                ["zstd", "-d", "-c", str(archive)],
                stdout=subprocess.PIPE,
            )
            subprocess.run(
                ["tar", "-x", "-C", str(dest)],
                stdin=proc.stdout,
                check=True,
            )
            if proc.stdout:
                proc.stdout.close()
            proc.wait()
        except (FileNotFoundError, subprocess.CalledProcessError):
            subprocess.run(
                ["tar", "--zstd", "-xf", str(archive), "-C", str(dest)],
                check=True,
            )
    elif name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest)
    else:
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(dest)


def _split_csv(holdout_root: Path, csv_name: str) -> Path | None:
    """Plate, crash, and DrivAer keep split lists in artifacts/.

    The FluidsBench packs put test.csv next to cases/ at the archive root.
    """
    for path in (
        holdout_root / "artifacts" / csv_name,
        holdout_root / csv_name,
    ):
        if path.is_file():
            return path
    return None


def load_holdout_cases(
    holdout_root: Path, benchmark_id: str
) -> list[dict[str, Any]]:
    """Return list of case dicts from the holdout split CSVs."""
    cfg = get_benchmark_config(benchmark_id)
    cases: list[dict[str, Any]] = []
    for split, csv_name in (("validation", "validation.csv"), ("test", "test.csv")):
        path = _split_csv(holdout_root, csv_name)
        if path is None:
            logger.info("No %s under %s", csv_name, holdout_root)
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            case_path = (row.get("case_path") or "").strip()
            if not case_path:
                continue
            rel = case_path[6:] if case_path.startswith("cases/") else case_path
            rel = rel.rstrip("/")
            case_dir = holdout_root / "cases" / rel
            case_id = Path(rel).name
            cases.append(
                {
                    "case_id": case_id,
                    "case_dir": case_dir,
                    "case_path": case_path,
                    "split": split,
                    "parameters": _parameters_from_row(row, cfg),
                    "truth_globals": _truth_globals_from_row(row, cfg),
                    "csv_row": dict(row),
                }
            )
    return cases


def _float_from_row(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key)
    if raw in (None, ""):
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _parameters_from_row(
    row: dict[str, str], cfg: BenchmarkEvalConfig
) -> dict[str, float]:
    params: dict[str, float] = {}
    for key in cfg.parameter_keys:
        value = _float_from_row(row, key)
        if value is not None:
            params[key] = value
        for alias in cfg.parameter_aliases.get(key, ()):
            alias_value = _float_from_row(row, alias)
            if alias_value is not None and key not in params:
                params[key] = alias_value
    return params


def _truth_globals_from_row(
    row: dict[str, str], cfg: BenchmarkEvalConfig
) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric in cfg.scalar_metrics:
        value = _float_from_row(row, metric.truth_key)
        if value is None:
            value = _float_from_row(row, f"{metric.truth_key}_gt")
        if value is not None:
            out[metric.truth_key] = value
    return out


def _is_appledouble(path: Path) -> bool:
    """macOS tar sidecars. ``._case_data.vtp`` sorts before the real mesh."""
    if path.name.startswith("._"):
        return True
    return "__MACOSX" in path.parts


def find_case_mesh(case_dir: Path) -> Path | None:
    if not case_dir.is_dir():
        return None
    for pattern in ("*.vtp", "*.vtu", "*.vtm", "*.vtk"):
        hits = [
            path
            for path in sorted(case_dir.rglob(pattern))
            if not _is_appledouble(path)
        ]
        if hits:
            return hits[0]
    return None


def load_mesh(path: Path) -> Any:
    import pyvista as pv

    return pv.read(str(path))


def field_r2(truth: np.ndarray, pred: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    if truth.size == 0 or truth.size != pred.size:
        return float("nan")
    ss_res = float(np.sum((truth - pred) ** 2))
    ss_tot = float(np.sum((truth - truth.mean()) ** 2))
    if ss_tot <= 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def relative_l1(truth: np.ndarray, pred: np.ndarray) -> float:
    """Andre-style relative L1: mean(|e|) / mean(|truth|)."""
    truth = np.asarray(truth, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    denom = float(np.mean(np.abs(truth)))
    if denom <= 0:
        return float("nan")
    return float(np.mean(np.abs(truth - pred)) / denom)


def rel_l2_against_train_mean(
    truth: np.ndarray, pred: np.ndarray, train_mean: np.ndarray
) -> float:
    """NING rel-L2: ‖ρ̂ − ρ‖ / ‖ρ − ρ̄_train‖.

    ρ̄_train is the mean training density at each node. The norms are
    unweighted. 0 is perfect. 1 matches the error of predicting that mean
    field. Nodal volume weights are not used.
    """
    truth = np.asarray(truth, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    baseline = np.asarray(train_mean, dtype=np.float64).ravel()
    if truth.size == 0 or truth.shape != pred.shape or truth.shape != baseline.shape:
        return float("nan")
    numer = float(np.linalg.norm(pred - truth))
    denom = float(np.linalg.norm(truth - baseline))
    if denom <= 0:
        return 0.0 if numer == 0 else float("nan")
    return numer / denom


_MIXINGTANK_TRAIN_MEAN_FILE = {
    "mixingtank-scenario-holdout": "mixingtank_train_mean.npy",
    "mixingtank-full-mesh-same-steps": "mixingtank_full_mesh_same_steps_train_mean.npy",
    "mixingtank-full-mesh-dt02": "mixingtank_full_mesh_dt02_train_mean.npy",
}


def load_mixingtank_train_mean(
    benchmark_id: str = "mixingtank-scenario-holdout",
) -> np.ndarray | None:
    """Mean training density at each node of this pack.

    The 4,096-node file is mean_sub. A full-node pack needs its own file.
    A missing file skips rel-L2 rather than scoring against the wrong mesh.
    """
    name = _MIXINGTANK_TRAIN_MEAN_FILE.get(
        benchmark_id, "mixingtank_train_mean.npy"
    )
    path = Path(__file__).resolve().parent / "data" / name
    if not path.is_file():
        logger.warning("Missing mixing-tank train mean at %s", path)
        return None
    mean = np.load(path)
    return np.asarray(mean, dtype=np.float64).ravel()


def rmse(truth: np.ndarray, pred: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    return float(math.sqrt(np.mean((truth - pred) ** 2)))


def principal_max_plane_stress(
    sxx: np.ndarray, syy: np.ndarray, sxy: np.ndarray
) -> np.ndarray:
    """Max principal from plane-stress tensor: (σx+σy)/2 + sqrt(((σx−σy)/2)² + τxy²)."""
    sxx = np.asarray(sxx, dtype=np.float64).ravel()
    syy = np.asarray(syy, dtype=np.float64).ravel()
    sxy = np.asarray(sxy, dtype=np.float64).ravel()
    avg = 0.5 * (sxx + syy)
    radius = np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy**2)
    return avg + radius


def peak_error_suite(truth: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    """Symington / NAFEMS peak + field errors on a scalar field."""
    truth = np.asarray(truth, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    if truth.size == 0 or truth.shape != pred.shape:
        return {
            "mae": None,
            "me": None,
            "rmse": None,
            "ae_in_peak": None,
            "ae_at_peak": None,
            "field_r2": None,
        }
    err = pred - truth
    abs_err = np.abs(err)
    i_peak = int(np.argmax(truth))
    gt_peak = float(truth[i_peak])
    pred_at_gt_peak = float(pred[i_peak])
    pred_peak = float(np.max(pred))
    r2 = field_r2(truth, pred)
    return {
        "mae": float(np.mean(abs_err)),
        "me": float(np.mean(err)),
        "rmse": float(math.sqrt(np.mean(err**2))),
        "ae_in_peak": abs(pred_peak - gt_peak),
        "ae_at_peak": abs(pred_at_gt_peak - gt_peak),
        "field_r2": float(r2) if r2 == r2 else None,
    }


def _mesh_arrays(mesh: Any) -> tuple[dict[str, np.ndarray], str]:
    """Prefer point_data; fall back to cell_data (DoMINO-style)."""
    if mesh is None:
        return {}, "none"
    point_names = list(getattr(mesh, "point_data", {}).keys())
    if point_names:
        return {k: np.asarray(mesh.point_data[k]) for k in point_names}, "point"
    cell_names = list(getattr(mesh, "cell_data", {}).keys())
    if cell_names:
        return {k: np.asarray(mesh.cell_data[k]) for k in cell_names}, "cell"
    return {}, "none"


_S1_NATIVE_TRUTH = ("S_Principal_Max", "S1_over_signet", "S1")
_S1_DIRECT_PRED = ("S1_pred", "S_Principal_Max_pred", "S1_over_signet_pred")
_STRESS_TENSOR = ("S_xx", "S_yy", "S_xy")


def resolve_s1_truth_pred(
    mesh: Any, output_point_fields: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Return (truth S1, pred S1, source).

    Truth prefers a native principal array. Solid holdouts have no S1 array,
    so truth is derived from plane-stress S_xx/S_yy/S_xy. Prediction accepts
    S1_pred or S_Principal_Max_pred on their own, or a predicted tensor.

    Source is one of: S_Principal_Max | S1_over_signet | S1 | derived_tensor.
    ``output_point_fields`` is unused; S1 is matched by array name, not by
    whichever field the plugin declared.
    """
    del output_point_fields
    data, _location = _mesh_arrays(mesh)
    if not data:
        return None

    truth_arr: np.ndarray | None = None
    truth_source: str | None = None
    for truth_key in _S1_NATIVE_TRUTH:
        if truth_key not in data:
            continue
        truth_arr = np.asarray(data[truth_key], dtype=np.float64).ravel()
        truth_source = truth_key
        break
    if truth_arr is None and all(k in data for k in _STRESS_TENSOR):
        truth_arr = principal_max_plane_stress(
            data["S_xx"], data["S_yy"], data["S_xy"]
        )
        truth_source = "derived_tensor"
    if truth_arr is None or truth_arr.size == 0 or truth_source is None:
        return None

    pred_arr: np.ndarray | None = None
    pred_source: str | None = None
    for pred_key in _S1_DIRECT_PRED:
        if pred_key not in data:
            continue
        pred_arr = np.asarray(data[pred_key], dtype=np.float64).ravel()
        pred_source = pred_key
        break
    if pred_arr is None and truth_source in _S1_NATIVE_TRUTH:
        pred_key = f"{truth_source}_pred"
        if pred_key in data:
            pred_arr = np.asarray(data[pred_key], dtype=np.float64).ravel()
            pred_source = pred_key
    if pred_arr is None and all(f"{k}_pred" in data for k in _STRESS_TENSOR):
        pred_arr = principal_max_plane_stress(
            data["S_xx_pred"], data["S_yy_pred"], data["S_xy_pred"]
        )
        pred_source = "derived_tensor"
    if pred_arr is None or pred_arr.shape != truth_arr.shape:
        return None

    if pred_source == "derived_tensor":
        source = "derived_tensor"
    elif truth_source in _S1_NATIVE_TRUTH:
        source = truth_source
    elif pred_source == "S1_pred":
        source = "S1"
    elif pred_source == "S_Principal_Max_pred":
        source = "S_Principal_Max"
    else:
        source = truth_source
    return truth_arr, pred_arr, source


def score_plate_s1_field(
    mesh: Any, output_point_fields: tuple[str, ...]
) -> tuple[dict[str, float], dict[str, Any]] | None:
    """Score S1 field (+ Symington peak suite). None if no usable field."""
    resolved = resolve_s1_truth_pred(mesh, output_point_fields)
    if resolved is None:
        return None
    truth_arr, pred_arr, source = resolved
    suite = peak_error_suite(truth_arr, pred_arr)
    r2_values: dict[str, float] = {}
    if suite["field_r2"] is not None:
        r2_values["S1"] = float(suite["field_r2"])
    rel = relative_l1(truth_arr, pred_arr)
    andre: dict[str, Any] = {
        "relative_l1": None if rel != rel else rel,
        "rmse": suite["rmse"],
        "mae": suite["mae"],
        "me": suite["me"],
        "ae_in_peak": suite["ae_in_peak"],
        "ae_at_peak": suite["ae_at_peak"],
        "s1_source": source,
    }
    return r2_values, andre


def _aggregate(values: list[float], mode: str | None) -> float | None:
    finite = [v for v in values if isinstance(v, (int, float)) and v == v]
    if not finite:
        return None
    if mode == "median":
        return float(np.median(finite))
    return float(np.mean(finite))


def _mesh_point_data(mesh: Any) -> dict[str, np.ndarray]:
    if mesh is None:
        return {}
    return {key: np.asarray(mesh.point_data[key]) for key in mesh.point_data.keys()}


def _resolve_pred_array(
    point_data: dict[str, np.ndarray],
    truth_key: str,
    output_point_fields: tuple[str, ...],
) -> np.ndarray | None:
    """Match ``{truth_key}_pred`` only.

    A declared output such as S1 must not be scored as von Mises just because
    the plugin listed it.
    """
    candidates = [f"{truth_key}_pred"]
    for name in output_point_fields:
        if name == truth_key:
            candidates.append(f"{name}_pred")
        elif name == f"{truth_key}_pred":
            candidates.append(name)
    for key in candidates:
        if key in point_data:
            return point_data[key]
    return None


def _iter_field_pairs(
    point_data: dict[str, np.ndarray],
    field_cfg: FieldMetricConfig,
    output_point_fields: tuple[str, ...],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    if field_cfg.truth_field and field_cfg.truth_field in point_data:
        truth_arr = np.asarray(point_data[field_cfg.truth_field])
        pred_arr = _resolve_pred_array(
            point_data, field_cfg.truth_field, output_point_fields
        )
        if pred_arr is not None:
            pred_arr = np.asarray(pred_arr)
            r2_base = field_cfg.r2_field_key or field_cfg.truth_field
            if truth_arr.ndim == 1 and pred_arr.ndim == 1:
                pairs[r2_base] = (truth_arr, pred_arr)
                return pairs
            if truth_arr.ndim == 2 and pred_arr.ndim == 2:
                count = min(truth_arr.shape[1], pred_arr.shape[1])
                for idx in range(count):
                    comp_key = (
                        f"{r2_base}_{idx}"
                        if count > 1
                        else r2_base
                    )
                    if field_cfg.r2_field_key_prefix:
                        comp_key = f"{field_cfg.r2_field_key_prefix}{idx}"
                    pairs[comp_key] = (truth_arr[:, idx], pred_arr[:, idx])
                return pairs

    truth_names = list(field_cfg.alt_truth_fields)
    if field_cfg.truth_field:
        truth_names.append(field_cfg.truth_field)

    for truth_name in truth_names:
        if truth_name not in point_data:
            continue
        truth_arr = np.asarray(point_data[truth_name])
        pred_arr = _resolve_pred_array(point_data, truth_name, output_point_fields)
        if pred_arr is None:
            continue
        pred_arr = np.asarray(pred_arr)
        r2_base = field_cfg.r2_field_key or truth_name
        if truth_arr.ndim == 1 and pred_arr.ndim == 1:
            pairs[r2_base] = (truth_arr, pred_arr)
            return pairs
        if truth_arr.ndim == 2 and pred_arr.ndim == 2:
            count = min(truth_arr.shape[1], pred_arr.shape[1])
            for idx in range(count):
                comp_key = (
                    f"{field_cfg.r2_field_key_prefix}{idx}"
                    if field_cfg.r2_field_key_prefix
                    else f"{r2_base}_{idx}"
                )
                pairs[comp_key] = (truth_arr[:, idx], pred_arr[:, idx])
            return pairs

    prefix = field_cfg.truth_field_prefix or field_cfg.r2_field_key_prefix
    if prefix:
        base_prefix = prefix.rstrip("_")
        for key in sorted(point_data.keys()):
            if key.startswith("__") or key.endswith("_pred"):
                continue
            if not (key.startswith(prefix) or key.startswith(base_prefix)):
                continue
            if key.endswith(("_0", "_1", "_2")) and key.count("_") >= 2:
                pred_key = f"{key}_pred"
                if pred_key in point_data:
                    pairs[key] = (point_data[key], point_data[pred_key])
                continue
            truth_arr = point_data[key]
            pred_arr = _resolve_pred_array(point_data, key, output_point_fields)
            if pred_arr is None:
                continue
            truth_arr = np.asarray(truth_arr)
            pred_arr = np.asarray(pred_arr)
            if truth_arr.ndim == 1 and pred_arr.ndim == 1:
                pairs[key] = (truth_arr, pred_arr)
            elif truth_arr.ndim == 2 and pred_arr.ndim == 2:
                count = min(truth_arr.shape[1], pred_arr.shape[1])
                for idx in range(count):
                    # Keep the timestep (or other suffix) in the key. Using only
                    # the shared prefix would overwrite earlier timesteps.
                    pairs[f"{key}_{idx}"] = (truth_arr[:, idx], pred_arr[:, idx])
        return pairs

    return pairs


def score_mesh_fields(
    mesh: Any,
    field_cfg: FieldMetricConfig,
    output_point_fields: tuple[str, ...],
    train_mean: np.ndarray | None = None,
    record_pooled: bool = False,
) -> tuple[dict[str, float], dict[str, float | None]]:
    """Return per-component R² keys and Andre metrics for one registry field metric."""
    point_data = _mesh_point_data(mesh)
    pairs = _iter_field_pairs(point_data, field_cfg, output_point_fields)
    r2_values: dict[str, float] = {}
    rel_l1_values: list[float] = []
    rel_l2_values: list[float] = []
    sse_parts: list[float] = []
    sum_parts: list[float] = []
    sumsq_parts: list[float] = []
    count_parts: list[int] = []
    rmse_values: list[float] = []
    rrmse_terms: list[float] = []

    for r2_key, (truth_arr, pred_arr) in pairs.items():
        r2 = field_r2(truth_arr, pred_arr)
        if r2 == r2:
            r2_values[r2_key] = float(r2)
        rel = relative_l1(truth_arr, pred_arr)
        if rel == rel:
            rel_l1_values.append(float(rel))
        if train_mean is not None:
            rel2 = rel_l2_against_train_mean(truth_arr, pred_arr, train_mean)
            if rel2 == rel2:
                rel_l2_values.append(float(rel2))
        if record_pooled:
            truth_f = np.asarray(truth_arr, dtype=np.float64).ravel()
            pred_f = np.asarray(pred_arr, dtype=np.float64).ravel()
            if truth_f.size and truth_f.shape == pred_f.shape:
                sse_parts.append(float(np.sum((pred_f - truth_f) ** 2)))
                sum_parts.append(float(np.sum(truth_f)))
                sumsq_parts.append(float(np.sum(truth_f ** 2)))
                count_parts.append(int(truth_f.size))
        root = rmse(truth_arr, pred_arr)
        if root == root:
            rmse_values.append(float(root))
        ratio = case_field_ratio(truth_arr, pred_arr)
        if ratio == ratio:
            rrmse_terms.append(float(ratio))

    andre: dict[str, float | None] = {
        "relative_l1": _aggregate(rel_l1_values, field_cfg.per_case_aggregate),
        "rmse": _aggregate(rmse_values, field_cfg.per_case_aggregate),
        "rrmse_term": float(np.mean(rrmse_terms)) if rrmse_terms else None,
    }
    if rel_l2_values:
        andre["rel_l2"] = _aggregate(rel_l2_values, field_cfg.per_case_aggregate)
    if count_parts:
        andre["sse"] = float(sum(sse_parts))
        andre["truth_sum"] = float(sum(sum_parts))
        andre["truth_sumsq"] = float(sum(sumsq_parts))
        andre["node_count"] = int(sum(count_parts))
    return r2_values, andre


def _shear_case_r2(
    r2_values: dict[str, Any], shear_fields: tuple[str, ...]
) -> float | None:
    """Mean of the component R²s on one case. Missing components are left out."""
    parts: list[float] = []
    for name in shear_fields:
        value = r2_values.get(name)
        if isinstance(value, (int, float)) and value == value:
            parts.append(float(value))
    if not parts:
        return None
    return float(np.mean(parts))


def _attach_shear_r2(r2_values: dict[str, float], protocol: Any) -> None:
    if protocol is None or getattr(protocol, "kind", None) != "car-aero":
        return
    value = _shear_case_r2(r2_values, protocol.shear_fields)
    if value is not None and protocol.shear_label:
        r2_values[protocol.shear_label] = value


def score_case(
    *,
    case_id: str,
    split: str,
    parameters: dict[str, float],
    truth_globals: dict[str, float],
    pred_globals: dict[str, float],
    mesh: Any,
    cfg: BenchmarkEvalConfig,
    output_point_fields: tuple[str, ...],
) -> dict[str, Any]:
    global_values: dict[str, Any] = {}
    for metric in cfg.scalar_metrics:
        truth = truth_globals.get(metric.truth_key)
        if truth is None:
            continue
        global_values[metric.truth_key] = truth
        pred = pred_globals.get(metric.truth_key)
        if pred is None:
            pred = pred_globals.get(metric.pred_key)
        if pred is None:
            pred = pred_globals.get(f"{metric.truth_key}_gt")
        if pred is not None:
            global_values[metric.pred_key] = pred
            err = abs(pred - truth)
            global_values[f"{metric.truth_key}_abs_error"] = err
            if abs(truth) > 1e-12:
                global_values[f"{metric.truth_key}_abs_pct_error"] = (
                    100.0 * err / abs(truth)
                )

    r2_values: dict[str, float] = {}
    field_metrics_by_metric: dict[str, dict[str, Any]] = {}

    for field_cfg in cfg.field_metrics:
        # Plate / NAFEMS S1: native principal / signet when present, else tensor.
        if is_plate_s1_benchmark(cfg.benchmark_id) and field_cfg.metric_name == "S1 (nodal)":
            s1 = score_plate_s1_field(mesh, output_point_fields)
            if s1 is None:
                continue
            component_r2, andre = s1
            r2_values.update(component_r2)
            field_metrics_by_metric[field_cfg.metric_name] = andre
            continue

        is_mixingtank = cfg.benchmark_id.startswith("mixingtank")
        train_mean = (
            load_mixingtank_train_mean(cfg.benchmark_id) if is_mixingtank else None
        )
        component_r2, andre = score_mesh_fields(
            mesh,
            field_cfg,
            output_point_fields,
            train_mean=train_mean,
            record_pooled=is_mixingtank,
        )
        r2_values.update(component_r2)
        protocol = cfg.source_protocol
        point_data = _mesh_point_data(mesh)
        if (
            protocol is not None
            and protocol.surface_mask_field
            and field_cfg.truth_field
            and protocol.surface_mask_field in point_data
            and field_cfg.truth_field in point_data
        ):
            pred_name = f"{field_cfg.truth_field}_pred"
            if pred_name in point_data:
                truth_arr = np.asarray(point_data[field_cfg.truth_field]).ravel()
                pred_arr = np.asarray(point_data[pred_name]).ravel()
                mask = np.asarray(point_data[protocol.surface_mask_field]).ravel() > 0.5
                andre["surface_mse"] = masked_mse(truth_arr, pred_arr, mask)
                andre["volume_mse"] = masked_mse(truth_arr, pred_arr, ~mask)
        if any(
            andre.get(key) is not None
            for key in (
                "relative_l1",
                "rel_l2",
                "rmse",
                "rrmse_term",
                "surface_mse",
                "volume_mse",
            )
        ):
            field_metrics_by_metric[field_cfg.metric_name] = andre

    _attach_shear_r2(r2_values, cfg.source_protocol)

    return {
        "case_id": case_id,
        "split": split,
        "parameters": parameters,
        "global_values": global_values,
        "r2_values": r2_values,
        "field_metrics_by_metric": field_metrics_by_metric,
    }


def write_rescale_style_outputs(out_dir: Path, scored: list[dict[str, Any]]) -> None:
    eval_dir = out_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for item in scored:
        case_id = item["case_id"]
        case_dir = eval_dir / f"prediction_{case_id}"
        case_dir.mkdir(parents=True, exist_ok=True)
        gv_path = case_dir / f"prediction_{case_id}_global_values.json"
        r2_path = case_dir / f"prediction_{case_id}_r2_values.json"
        gv_path.write_text(json.dumps(item["global_values"], indent=2), encoding="utf-8")
        r2_path.write_text(json.dumps(item["r2_values"], indent=2), encoding="utf-8")
        extra = {
            "field_metrics_by_metric": item.get("field_metrics_by_metric", {}),
            "parameters": item.get("parameters", {}),
            "split": item.get("split"),
        }
        (case_dir / f"prediction_{case_id}_metrics_extra.json").write_text(
            json.dumps(extra, indent=2), encoding="utf-8"
        )


def summarize(
    scored: list[dict[str, Any]], cfg: BenchmarkEvalConfig
) -> dict[str, Any]:
    r2_all: list[float] = []
    rel_l1_all: list[float] = []
    rmse_all: list[float] = []

    for item in scored:
        for v in item.get("r2_values", {}).values():
            if isinstance(v, (int, float)) and v == v:
                r2_all.append(float(v))
        for metrics in item.get("field_metrics_by_metric", {}).values():
            rel = metrics.get("relative_l1")
            root = metrics.get("rmse")
            if isinstance(rel, (int, float)) and rel == rel:
                rel_l1_all.append(float(rel))
            if isinstance(root, (int, float)) and root == root:
                rmse_all.append(float(root))

    primary_r2: list[float] = []
    for item in scored:
        for field_cfg in cfg.field_metrics:
            if field_cfg.r2_field_key and field_cfg.r2_field_key in item.get(
                "r2_values", {}
            ):
                value = item["r2_values"][field_cfg.r2_field_key]
                if value == value:
                    primary_r2.append(float(value))
            elif field_cfg.r2_field_key_prefix:
                matched = [
                    float(v)
                    for k, v in item.get("r2_values", {}).items()
                    if k.startswith(field_cfg.r2_field_key_prefix) and v == v
                ]
                agg = _aggregate(matched, field_cfg.per_case_aggregate)
                if agg is not None:
                    primary_r2.append(agg)

    nodal_aggregate = cfg.nodal_case_aggregate
    mean_primary_r2 = _aggregate(primary_r2, nodal_aggregate)

    summary: dict[str, Any] = {
        "case_count": len(scored),
        "mean_field_r2": mean_primary_r2,
        "mean_field_relative_l1": _aggregate(rel_l1_all, "mean"),
        "mean_field_rmse": _aggregate(rmse_all, "mean"),
        "cases": scored,
    }
    source = _source_metrics(scored, cfg)
    if source is not None:
        summary["source_metrics"] = source
        published = _published_report(scored, cfg, source)
        summary["dossier"] = published["dossier"]
        summary["columns"] = published["columns"]
        if source.get("kind") == "car-aero":
            global_avg = _finite(source.get("global_accuracy"))
            nodal_avg = _finite(source.get("nodal_r2"))
            if global_avg is not None:
                summary["globalAvg"] = global_avg
            if nodal_avg is not None:
                summary["nodalAvg"] = nodal_avg
                summary["mean_field_r2"] = nodal_avg
            if global_avg is not None and nodal_avg is not None:
                summary["combinedScore"] = math.sqrt(
                    max(0.0, global_avg) * max(0.0, nodal_avg)
                )
    report = _mixingtank_report(scored, cfg, mean_primary_r2)
    if report is not None:
        summary["columns"] = report["columns"]
        summary["dossier"] = report["dossier"]
    return summary


def _pooled_r2(scored: list[dict[str, Any]]) -> float | None:
    """R² over every test frame and node, using the mean of that whole set.

    This is Raphael's R². A per-frame R² stays low because one frame's own
    mean already explains the stratified interface.
    """
    sse = 0.0
    total = 0.0
    sumsq = 0.0
    count = 0
    for item in scored:
        block = (item.get("field_metrics_by_metric") or {}).get("Density (nodal)") or {}
        if not isinstance(block.get("node_count"), int):
            return None
        sse += float(block["sse"])
        total += float(block["truth_sum"])
        sumsq += float(block["truth_sumsq"])
        count += int(block["node_count"])
    if count <= 1:
        return None
    ss_tot = sumsq - (total * total) / count
    if ss_tot <= 0:
        return 1.0 if sse == 0 else 0.0
    return float(1.0 - sse / ss_tot)


def _mixingtank_report(
    scored: list[dict[str, Any]],
    cfg: BenchmarkEvalConfig,
    mean_r2: float | None,
) -> dict[str, Any] | None:
    """Published mixing-tank columns: mean of per-case rel-L2, RMSE, and R².

    rel-L2 uses the mean training field as the denominator and ignores nodal
    volume weights. The leaderboard number is the mean across test cases.
    """
    if not cfg.benchmark_id.startswith("mixingtank"):
        return None
    rels: list[float] = []
    rmses: list[float] = []
    for item in scored:
        block = (item.get("field_metrics_by_metric") or {}).get("Density (nodal)") or {}
        rel = block.get("rel_l2")
        root = block.get("rmse")
        if isinstance(rel, (int, float)) and rel == rel:
            rels.append(float(rel))
        if isinstance(root, (int, float)) and root == root:
            rmses.append(float(root))
    if not rels and not rmses:
        return None
    columns: dict[str, float] = {}
    dossier: list[dict[str, str]] = []
    if rels:
        rel_mean = float(np.mean(rels))
        columns["Density rel-L2"] = rel_mean
        dossier.append({"label": "Density rel-L2", "value": _fmt(rel_mean, 4)})
    if rmses:
        rmse_mean = float(np.mean(rmses))
        columns["Density RMSE"] = rmse_mean
        dossier.append({"label": "Density RMSE (kg/m³)", "value": _fmt(rmse_mean, 3)})
    pooled_r2 = _pooled_r2(scored)
    if pooled_r2 is not None:
        columns["Density (nodal)"] = pooled_r2
        dossier.append({"label": "Density R²", "value": _fmt(pooled_r2, 4)})
    elif isinstance(mean_r2, float) and mean_r2 == mean_r2:
        dossier.append({"label": "Density R²", "value": _fmt(mean_r2, 4)})
    dossier.append(
        {
            "label": "rel-L2",
            "value": "‖error‖ / ‖CFD − mean training field‖, unweighted",
        }
    )
    return {"columns": columns, "dossier": dossier}


def _source_metrics(
    scored: list[dict[str, Any]], cfg: BenchmarkEvalConfig
) -> dict[str, Any] | None:
    """AirfRANS or PLAID reductions across the scored holdout cases."""
    protocol = cfg.source_protocol
    if protocol is None or not scored:
        return None

    scalars: dict[str, Any] = {}
    for metric in cfg.scalar_metrics:
        truth: list[float] = []
        pred: list[float] = []
        for item in scored:
            values = item.get("global_values") or {}
            t = values.get(metric.truth_key)
            p = values.get(metric.pred_key)
            if isinstance(t, (int, float)) and isinstance(p, (int, float)):
                truth.append(float(t))
                pred.append(float(p))
        if not truth:
            continue
        mean_rel, std_rel = relative_error_stats(np.array(truth), np.array(pred))
        truth_arr = np.array(truth)
        pred_arr = np.array(pred)
        scalars[metric.truth_key] = {
            "spearman": spearman(truth_arr, pred_arr),
            "relative_error_mean": mean_rel,
            "relative_error_std": std_rel,
            "rrmse": scalar_rrmse(truth_arr, pred_arr),
            "r2": scalar_r2(truth_arr, pred_arr),
            "mae": scalar_mae(truth_arr, pred_arr),
            "accuracy": mean_accuracy(truth_arr, pred_arr),
        }

    fields: dict[str, Any] = {}
    for field_cfg in cfg.field_metrics:
        terms: list[float] = []
        surface: list[float] = []
        volume: list[float] = []
        for item in scored:
            block = (item.get("field_metrics_by_metric") or {}).get(field_cfg.metric_name) or {}
            term = block.get("rrmse_term")
            if isinstance(term, (int, float)) and term == term:
                terms.append(float(term))
            for key, bucket in (("surface_mse", surface), ("volume_mse", volume)):
                value = block.get(key)
                if isinstance(value, (int, float)) and value == value:
                    bucket.append(float(value))
        if not terms and not surface:
            continue
        fields[field_cfg.metric_name] = {
            "rrmse": field_rrmse(terms),
            "surface_mse": float(np.mean(surface)) if surface else None,
            "volume_mse": float(np.mean(volume)) if volume else None,
        }

    headline_components: list[float] = []
    if protocol.kind == "plaid":
        for name in protocol.headline_fields:
            rrmse = (fields.get(name) or {}).get("rrmse")
            if isinstance(rrmse, float) and rrmse == rrmse:
                headline_components.append(rrmse)
        for metric in cfg.scalar_metrics:
            rrmse = (scalars.get(metric.truth_key) or {}).get("rrmse")
            if isinstance(rrmse, float) and rrmse == rrmse:
                headline_components.append(rrmse)

    car = _car_aero_field_summary(scored, protocol) if protocol.kind == "car-aero" else {}
    if protocol.kind == "airfrans":
        note = "AirfRANS Spearman is on the scalar head. Integrated forces are not in this summary."
    elif protocol.kind == "car-aero":
        note = (
            "Force R² can be negative. Global quantities is scalar accuracy of the published forces. "
            "Full field is the mean of Cp R² and one shear R²."
        )
    else:
        note = "total_error is the mean RRMSE of the published fields and scalars."

    return {
        "kind": protocol.kind,
        "scalars": scalars,
        "fields": fields,
        "total_error": total_error(headline_components) if protocol.kind == "plaid" else None,
        "note": note,
        **car,
    }


def _fmt(value: float, digits: int = 4) -> str:
    if not isinstance(value, (int, float)) or value != value:
        return "—"
    return f"{float(value):.{digits}f}"


def _pct(value: float) -> str:
    if not isinstance(value, (int, float)) or value != value:
        return "—"
    return f"{100.0 * float(value):.2f}%"


def _mean_field_r2(scored: list[dict[str, Any]], r2_key: str) -> float:
    values = [
        float(item["r2_values"][r2_key])
        for item in scored
        if isinstance((item.get("r2_values") or {}).get(r2_key), (int, float))
        and (item.get("r2_values") or {})[r2_key] == (item.get("r2_values") or {})[r2_key]
    ]
    if not values:
        return float("nan")
    return float(np.mean(values))


_FORCE_LABEL = {"cd": "Cd", "cl": "Cl", "cs": "Cs", "cmy": "Cmy"}


def _finite(value: Any) -> float | None:
    if isinstance(value, (int, float)) and value == value:
        return float(value)
    return None


def _car_aero_field_summary(
    scored: list[dict[str, Any]], protocol: Any
) -> dict[str, Any]:
    """Pooled force accuracy, Cp R², and one shear R²."""
    pooled_truth: list[float] = []
    pooled_pred: list[float] = []
    cp_values: list[float] = []
    shear_values: list[float] = []
    for item in scored:
        r2_values = item.get("r2_values") or {}
        cp = r2_values.get(protocol.cp_field)
        if isinstance(cp, (int, float)) and cp == cp:
            cp_values.append(float(cp))
        shear = _shear_case_r2(r2_values, protocol.shear_fields)
        if shear is None:
            labeled = r2_values.get(protocol.shear_label)
            if isinstance(labeled, (int, float)) and labeled == labeled:
                shear = float(labeled)
        if shear is not None:
            shear_values.append(shear)

    # Pool every published force. A zero truth is dropped inside mean_accuracy.
    for item in scored:
        values = item.get("global_values") or {}
        for key in _FORCE_LABEL:
            truth = values.get(key)
            pred = values.get(f"{key}_pred")
            if isinstance(truth, (int, float)) and isinstance(pred, (int, float)):
                if truth == truth and pred == pred:
                    pooled_truth.append(float(truth))
                    pooled_pred.append(float(pred))

    cp_r2 = float(np.mean(cp_values)) if cp_values else float("nan")
    shear_r2 = float(np.mean(shear_values)) if shear_values else float("nan")
    nodal_parts = [value for value in (cp_r2, shear_r2) if value == value]
    nodal = float(np.mean(nodal_parts)) if nodal_parts else float("nan")
    if pooled_truth:
        global_accuracy = mean_accuracy(np.array(pooled_truth), np.array(pooled_pred))
    else:
        global_accuracy = float("nan")
    return {
        "global_accuracy": global_accuracy,
        "cp_r2": cp_r2,
        "shear_r2": shear_r2,
        "nodal_r2": nodal,
    }


def _car_aero_report(
    cfg: BenchmarkEvalConfig,
    source: dict[str, Any],
) -> dict[str, Any]:
    protocol = cfg.source_protocol
    shear_label = protocol.shear_label if protocol else "Wall shear"
    note = protocol.reference_note if protocol else ""
    scalars: dict[str, Any] = source.get("scalars") or {}
    dossier: list[dict[str, str]] = [
        {
            "label": "Force coefficients",
            "value": f"Test cases only. R², MAE, and scalar accuracy. {note}".strip(),
        }
    ]
    columns: dict[str, float] = {}
    for metric in cfg.scalar_metrics:
        block = scalars.get(metric.truth_key) or {}
        name = _FORCE_LABEL.get(metric.truth_key, metric.truth_key)
        r2 = _finite(block.get("r2"))
        mae = _finite(block.get("mae"))
        accuracy = _finite(block.get("accuracy"))
        if r2 is not None:
            columns[f"{metric.truth_key}R2"] = r2
        if mae is not None:
            columns[f"{metric.truth_key}Mae"] = mae
        dossier.append({"label": f"{name} R²", "value": _fmt(r2)})
        dossier.append({"label": f"{name} MAE", "value": _fmt(mae)})
        dossier.append({"label": f"{name} accuracy", "value": _fmt(accuracy)})

    cp_r2 = _finite(source.get("cp_r2"))
    shear_r2 = _finite(source.get("shear_r2"))
    nodal = _finite(source.get("nodal_r2"))
    if cp_r2 is not None:
        columns["cpR2"] = cp_r2
    if shear_r2 is not None:
        columns["shearR2"] = shear_r2
    if nodal is not None:
        columns["fieldR2"] = nodal
    dossier.append({"label": "Cp field R²", "value": _fmt(cp_r2)})
    dossier.append({"label": f"{shear_label} field R²", "value": _fmt(shear_r2)})
    dossier.append(
        {
            "label": f"{shear_label} definition",
            "value": (
                "Mean of the X, Y, and Z R² on each case, then the mean across test cases. "
                "Equal weight with Cp."
            ),
        }
    )
    return {"dossier": dossier, "columns": columns}


def _published_report(
    scored: list[dict[str, Any]],
    cfg: BenchmarkEvalConfig,
    source: dict[str, Any],
) -> dict[str, Any]:
    """Dossier lines and leaderboard columns, same labels as scores.json."""
    protocol = cfg.source_protocol
    kind = source.get("kind")
    if kind == "car-aero":
        return _car_aero_report(cfg, source)
    scalars: dict[str, Any] = source.get("scalars") or {}
    fields: dict[str, Any] = source.get("fields") or {}
    dossier: list[dict[str, str]] = []
    columns: dict[str, float] = {}

    if kind == "airfrans":
        dossier.append(
            {
                "label": "Force coefficients",
                "value": (
                    "Spearman and relative error are the scalar head. "
                    "They are not the integrated pressure plus skin friction."
                ),
            }
        )
    else:
        total = source.get("total_error")
        dossier.append({"label": "total_error", "value": _fmt(total)})
        if isinstance(total, (int, float)) and total == total:
            columns["totalError"] = float(total)
        extra = ", ".join(protocol.extra_fields) if protocol and protocol.extra_fields else "none"
        dossier.append({"label": "Left out of total_error", "value": extra})

    for metric in cfg.scalar_metrics:
        block = scalars.get(metric.truth_key) or {}
        name = metric.truth_key
        dossier.append({"label": f"{name} Spearman, scalar head", "value": _fmt(block.get("spearman"), 3)})
        dossier.append({"label": f"{name} relative error, mean", "value": _pct(block.get("relative_error_mean"))})
        dossier.append({"label": f"{name} relative error, std", "value": _pct(block.get("relative_error_std"))})
        dossier.append({"label": f"{name} RRMSE", "value": _fmt(block.get("rrmse"))})
        spearman_value = block.get("spearman")
        if name == "Cl" and isinstance(spearman_value, (int, float)) and spearman_value == spearman_value:
            columns["rhoLift"] = float(spearman_value)
        elif name == "Cd" and isinstance(spearman_value, (int, float)) and spearman_value == spearman_value:
            columns["rhoDrag"] = float(spearman_value)

    headline = set(protocol.headline_fields) if protocol else set()
    field_r2_means: list[float] = []
    for field_cfg in cfg.field_metrics:
        name = field_cfg.metric_name
        block = fields.get(name) or {}
        if kind == "airfrans":
            role = "field"
        elif name in headline:
            role = "in total_error"
        else:
            role = "reported, not in total_error"
        mean_r2 = _mean_field_r2(scored, field_cfg.r2_field_key or name)
        if mean_r2 == mean_r2:
            field_r2_means.append(mean_r2)
        dossier.append({"label": f"{name} field R²", "value": _fmt(mean_r2, 3)})
        dossier.append({"label": f"{name} field RRMSE ({role})", "value": _fmt(block.get("rrmse"))})
        if kind == "airfrans":
            dossier.append({"label": f"{name} MSE, airfoil surface", "value": _fmt(block.get("surface_mse"))})
            dossier.append({"label": f"{name} MSE, volume", "value": _fmt(block.get("volume_mse"))})

    if field_r2_means:
        columns["fieldR2"] = float(np.mean(field_r2_means))

    return {"dossier": dossier, "columns": columns}
