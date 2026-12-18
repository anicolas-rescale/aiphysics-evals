"""Benchmark eval config aligned with lib/benchmarks/benchmark-registry.ts."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScalarMetricConfig:
    metric_name: str
    truth_key: str

    @property
    def pred_key(self) -> str:
        return f"{self.truth_key}_pred"


@dataclass(frozen=True)
class FieldMetricConfig:
    metric_name: str
    truth_field: str | None = None
    truth_field_prefix: str | None = None
    r2_field_key: str | None = None
    r2_field_key_prefix: str | None = None
    per_case_aggregate: str | None = None  # "mean" | "median"
    alt_truth_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceProtocol:
    """Which source-benchmark reduction to attach to a summary.

    ``airfrans`` reports Spearman and relative error on each scalar head, plus
    field MSE when a surface mask is present. ``plaid`` reports relative RMSE
    on the headline fields and every scalar, then their unweighted mean.
    ``car-aero`` reports force R², MAE, and scalar accuracy, plus Cp R² and
    one wall-shear R². The three shear components are averaged per case first.
    """

    kind: str
    headline_fields: tuple[str, ...] = ()
    extra_fields: tuple[str, ...] = ()
    surface_mask_field: str | None = None
    cp_field: str = ""
    shear_fields: tuple[str, ...] = ()
    shear_label: str = ""
    reference_note: str = ""


@dataclass(frozen=True)
class BenchmarkEvalConfig:
    benchmark_id: str
    holdout_splits: tuple[str, ...]
    parameter_keys: tuple[str, ...]
    scalar_metrics: tuple[ScalarMetricConfig, ...]
    field_metrics: tuple[FieldMetricConfig, ...] = ()
    parameter_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    nodal_case_aggregate: str = "mean"
    source_protocol: SourceProtocol | None = None


PLATE = BenchmarkEvalConfig(
    benchmark_id="plate-with-hole",
    holdout_splits=("test", "validation"),
    parameter_keys=("hole_diameter",),
    scalar_metrics=(
        ScalarMetricConfig("VM (global)", "max_von_mises_mpa"),
        ScalarMetricConfig("Kt (global)", "stress_concentration_factor"),
    ),
    field_metrics=(
        FieldMetricConfig(
            metric_name="VM (nodal)",
            truth_field="S_Mises",
            r2_field_key="S_Mises",
            alt_truth_fields=("von_mises", "VM"),
        ),
        # Prefer native principal / signet fields when present; otherwise the
        # scorer derives S1 from plane-stress S_xx/S_yy/S_xy (+ preds).
        FieldMetricConfig(
            metric_name="S1 (nodal)",
            truth_field="S_Principal_Max",
            r2_field_key="S1",
            alt_truth_fields=("S1_over_signet", "S1"),
        ),
    ),
)

_NAFEMS_PARAMS = (
    "d_mm",
    "t_mm",
    "L_mm",
    "W_mm",
    "offset_w_mm",
    "offset_z_mm",
    "F_N",
)
_NAFEMS_SCALARS = (
    ScalarMetricConfig("S1 (global)", "peak_S1_MPa"),
    ScalarMetricConfig("Kt (global)", "Ktn_measured"),
)
# D5 and D6 are off-center. The dataset pages do not report Kt.
_NAFEMS_SCALARS_NO_KT = (ScalarMetricConfig("S1 (global)", "peak_S1_MPa"),)
_NAFEMS_FIELDS = (
    FieldMetricConfig(
        metric_name="S1 (nodal)",
        truth_field="S_Principal_Max",
        r2_field_key="S1",
        alt_truth_fields=("S1_over_signet", "S1"),
    ),
)


def _nafems(n: int) -> BenchmarkEvalConfig:
    return BenchmarkEvalConfig(
        benchmark_id=f"nafems-d{n}",
        holdout_splits=("test",),
        parameter_keys=_NAFEMS_PARAMS,
        scalar_metrics=_NAFEMS_SCALARS if n < 5 else _NAFEMS_SCALARS_NO_KT,
        field_metrics=_NAFEMS_FIELDS,
    )


NAFEMS_D1 = _nafems(1)
NAFEMS_D2 = _nafems(2)
NAFEMS_D3 = _nafems(3)
NAFEMS_D4 = _nafems(4)
NAFEMS_D5 = _nafems(5)
NAFEMS_D6 = _nafems(6)

AIRFOIL = BenchmarkEvalConfig(
    benchmark_id="airfoil-2d",
    holdout_splits=("test", "validation"),
    parameter_keys=("AoA", "angle_of_attack"),
    parameter_aliases={"AoA": ("angle_of_attack", "aoa")},
    scalar_metrics=(
        ScalarMetricConfig("Cl (global)", "Cl"),
        ScalarMetricConfig("Cd (global)", "Cd"),
    ),
    field_metrics=(
        FieldMetricConfig(
            metric_name="Cp (nodal)",
            truth_field="Cp",
            r2_field_key="Cp",
        ),
    ),
)

DRIVAERML = BenchmarkEvalConfig(
    benchmark_id="drivaerml",
    holdout_splits=("test",),
    parameter_keys=("geo_param_Vehicle_Length",),
    scalar_metrics=(
        ScalarMetricConfig("Cd (global)", "force_mom_Cd"),
        ScalarMetricConfig("Cl (global)", "force_mom_Cl"),
    ),
    field_metrics=(
        FieldMetricConfig(
            metric_name="Mean Cp (nodal)",
            truth_field="CpMeanTrim",
            r2_field_key="CpMeanTrim",
        ),
        FieldMetricConfig(
            metric_name="Wall shear (nodal)",
            truth_field="wallShearStressMeanTrim",
            truth_field_prefix="wallShearStressMeanTrim_",
            r2_field_key_prefix="wallShearStressMeanTrim_",
            per_case_aggregate="mean",
        ),
    ),
)

OPENRADIOSS = BenchmarkEvalConfig(
    benchmark_id="openradioss-car",
    holdout_splits=("test", "validation"),
    parameter_keys=(
        "front_bumper_thickness_mm",
        "rear_bumper_thickness_mm",
        "engine_oil_pan_thickness_mm",
        "a_pillar_thickness_left_mm",
    ),
    scalar_metrics=(),
    field_metrics=(
        FieldMetricConfig(
            metric_name="Displacement (nodal)",
            truth_field_prefix="displacement_",
            r2_field_key_prefix="displacement_",
            per_case_aggregate="median",
        ),
    ),
    nodal_case_aggregate="mean",
)

HILIFTAEROML = BenchmarkEvalConfig(
    benchmark_id="hiliftaeroml",
    # Same test/validation assignment as the published HiLift split.
    holdout_splits=("test", "validation"),
    parameter_keys=(
        "geo_param_AoA",
        "geo_param_IB_Flap_Deflection",
        "geo_param_OB_Flap_Deflection",
        "geo_param_IB_Flap_Gap_Multiplier",
        "geo_param_OB_Flap_Gap_Multiplier",
        "geo_param_IB_Slat_Deflection",
        "geo_param_OB_Slat_Deflection",
        "geo_param_IB_Slat_Gap_Multiplier",
        "geo_param_OB_Slat_Gap_Multiplier",
    ),
    scalar_metrics=(
        ScalarMetricConfig("Cd (global)", "force_mom_Cd"),
        ScalarMetricConfig("Cl (global)", "force_mom_Cl"),
        ScalarMetricConfig("Cm (global)", "force_mom_Cm"),
    ),
    field_metrics=(
        FieldMetricConfig(
            metric_name="Mean Cp (nodal)",
            truth_field="CpMeanTrim",
            r2_field_key="CpMeanTrim",
        ),
        FieldMetricConfig(
            metric_name="Wall shear (nodal)",
            truth_field="wallShearStressMeanTrim",
            truth_field_prefix="wallShearStressMeanTrim_",
            r2_field_key_prefix="wallShearStressMeanTrim_",
            per_case_aggregate="mean",
        ),
    ),
)

def _airfrans(benchmark_id: str) -> BenchmarkEvalConfig:
    return BenchmarkEvalConfig(
        benchmark_id=benchmark_id,
        holdout_splits=("test",),
        parameter_keys=("AoA", "Re"),
        scalar_metrics=(
            ScalarMetricConfig("Cl (global)", "Cl"),
            ScalarMetricConfig("Cd (global)", "Cd"),
        ),
        field_metrics=tuple(
            FieldMetricConfig(metric_name=name, truth_field=name, r2_field_key=name)
            for name in ("pressure", "Ux", "Uy", "nu_t")
        ),
        source_protocol=SourceProtocol(
            kind="airfrans",
            headline_fields=("pressure", "Ux", "Uy", "nu_t"),
            surface_mask_field="surface",
        ),
    )


def _vki(benchmark_id: str) -> BenchmarkEvalConfig:
    return BenchmarkEvalConfig(
        benchmark_id=benchmark_id,
        holdout_splits=("test",),
        parameter_keys=("angle_in", "mach_out"),
        scalar_metrics=tuple(
            ScalarMetricConfig(f"{name} (global)", name)
            for name in ("Q", "power", "Pr", "Tr", "eth_is", "angle_out")
        ),
        field_metrics=tuple(
            FieldMetricConfig(metric_name=name, truth_field=name, r2_field_key=name)
            for name in ("nut", "mach", "ro", "rou", "rov", "roe")
        ),
        source_protocol=SourceProtocol(
            kind="plaid",
            headline_fields=("nut", "mach"),
            extra_fields=("ro", "rou", "rov", "roe"),
        ),
    )


def _rotor(benchmark_id: str) -> BenchmarkEvalConfig:
    return BenchmarkEvalConfig(
        benchmark_id=benchmark_id,
        holdout_splits=("test",),
        parameter_keys=("Omega", "P"),
        scalar_metrics=tuple(
            ScalarMetricConfig(f"{name} (global)", name)
            for name in ("Massflow", "Compression_ratio", "Efficiency")
        ),
        field_metrics=tuple(
            FieldMetricConfig(metric_name=name, truth_field=name, r2_field_key=name)
            for name in ("Density", "Pressure", "Temperature")
        ),
        source_protocol=SourceProtocol(
            kind="plaid",
            headline_fields=("Density", "Pressure", "Temperature"),
        ),
    )


AIRFRANS_FULL = _airfrans("airfrans-full")
AIRFRANS_SCARCE = _airfrans("airfrans-scarce")
AIRFRANS_AOA = _airfrans("airfrans-aoa")
AIRFRANS_REYNOLDS = _airfrans("airfrans-reynolds")
VKI_LABELED = _vki("vki-ls59-labeled")
VKI_TRAIN_8 = _vki("vki-ls59-train-8")
VKI_TRAIN_16 = _vki("vki-ls59-train-16")
VKI_TRAIN_32 = _vki("vki-ls59-train-32")
VKI_TRAIN_64 = _vki("vki-ls59-train-64")
VKI_TRAIN_125 = _vki("vki-ls59-train-125")
VKI_TRAIN_250 = _vki("vki-ls59-train-250")
VKI_TRAIN_500 = _vki("vki-ls59-train-500")
ROTOR_PN = _rotor("rotor37-physicsnemo")
ROTOR_TRAIN_8 = _rotor("rotor37-train-8")
ROTOR_TRAIN_16 = _rotor("rotor37-train-16")
ROTOR_TRAIN_32 = _rotor("rotor37-train-32")
ROTOR_TRAIN_64 = _rotor("rotor37-train-64")
ROTOR_TRAIN_125 = _rotor("rotor37-train-125")
ROTOR_TRAIN_250 = _rotor("rotor37-train-250")
ROTOR_TRAIN_500 = _rotor("rotor37-train-500")


def _ahmed(benchmark_id: str) -> BenchmarkEvalConfig:
    return BenchmarkEvalConfig(
        benchmark_id=benchmark_id,
        holdout_splits=("test",),
        parameter_keys=(
            "body_length",
            "body_height",
            "body_width",
            "front_arc_diameter",
            "slant_angle_length",
            "slant_angle_height",
            "slant_surface_length",
            "slant_angle_degrees",
        ),
        scalar_metrics=(
            ScalarMetricConfig("Cd (global)", "cd"),
            ScalarMetricConfig("Cl (global)", "cl"),
        ),
        field_metrics=tuple(
            FieldMetricConfig(metric_name=name, truth_field=name, r2_field_key=name)
            for name in (
                "Cp",
                "wallShearStress_x",
                "wallShearStress_y",
                "wallShearStress_z",
            )
        ),
        source_protocol=SourceProtocol(
            kind="car-aero",
            cp_field="Cp",
            shear_fields=(
                "wallShearStress_x",
                "wallShearStress_y",
                "wallShearStress_z",
            ),
            shear_label="Wall shear",
            reference_note="Reference area is 0.112 m².",
        ),
    )


def _windsor(benchmark_id: str) -> BenchmarkEvalConfig:
    return BenchmarkEvalConfig(
        benchmark_id=benchmark_id,
        holdout_splits=("test",),
        parameter_keys=(
            "ratio_length_front_rear",
            "ratio_length_back_fast",
            "ratio_height_nose_windshield",
            "ratio_height_fast_back",
            "side_taper",
            "clearance",
            "bottom_taper_angle",
        ),
        scalar_metrics=(
            ScalarMetricConfig("Cd (global)", "cd"),
            ScalarMetricConfig("Cs (global)", "cs"),
            ScalarMetricConfig("Cl (global)", "cl"),
            ScalarMetricConfig("Cmy (global)", "cmy"),
        ),
        field_metrics=tuple(
            FieldMetricConfig(metric_name=name, truth_field=name, r2_field_key=name)
            for name in ("cpavg", "cfxavg", "cfyavg", "cfzavg")
        ),
        source_protocol=SourceProtocol(
            kind="car-aero",
            cp_field="cpavg",
            shear_fields=("cfxavg", "cfyavg", "cfzavg"),
            shear_label="Skin friction",
            reference_note="Reference area is the published frontal area.",
        ),
    )


def _blended(benchmark_id: str) -> BenchmarkEvalConfig:
    return BenchmarkEvalConfig(
        benchmark_id=benchmark_id,
        holdout_splits=("test",),
        parameter_keys=(
            "B1",
            "B2",
            "B3",
            "C2",
            "C3",
            "C4",
            "S1",
            "S2",
            "S3",
            "alt_kft",
            "mach",
            "alpha_deg",
            "reynolds",
        ),
        scalar_metrics=(
            ScalarMetricConfig("Cd (global)", "cd"),
            ScalarMetricConfig("Cl (global)", "cl"),
            ScalarMetricConfig("Cmy (global)", "cmy"),
        ),
        field_metrics=tuple(
            FieldMetricConfig(metric_name=name, truth_field=name, r2_field_key=name)
            for name in ("cp", "cf_x", "cf_y", "cf_z")
        ),
        source_protocol=SourceProtocol(
            kind="car-aero",
            cp_field="cp",
            shear_fields=("cf_x", "cf_y", "cf_z"),
            shear_label="Skin friction",
            reference_note="Reference area and length are 1.",
        ),
    )


AHMED_SCARCE = _ahmed("ahmedml-scarce")
AHMED_SUPER_SCARCE = _ahmed("ahmedml-super-scarce")
WINDSOR_SCARCE = _windsor("windsorml-scarce")
WINDSOR_SUPER_SCARCE = _windsor("windsorml-super-scarce")
BLENDED_GEOMETRY = _blended("blendednet-geometry-holdout")
BLENDED_SUPER_SCARCE = _blended("blendednet-super-scarce")

def _mixingtank(benchmark_id: str) -> BenchmarkEvalConfig:
    # Validation is in the holdout archive and stays out of the published number.
    # All three packs score density the same way.
    return BenchmarkEvalConfig(
        benchmark_id=benchmark_id,
        holdout_splits=("test",),
        parameter_keys=("mu", "t"),
        scalar_metrics=(),
        field_metrics=(
            FieldMetricConfig(
                metric_name="Density (nodal)",
                truth_field="density",
                r2_field_key="density",
            ),
        ),
    )


MIXINGTANK = _mixingtank("mixingtank-scenario-holdout")
MIXINGTANK_FULL_SAME_STEPS = _mixingtank("mixingtank-full-mesh-same-steps")
MIXINGTANK_FULL_DT02 = _mixingtank("mixingtank-full-mesh-dt02")

BENCHMARK_EVAL_CONFIG: dict[str, BenchmarkEvalConfig] = {
    cfg.benchmark_id: cfg
    for cfg in (
        PLATE,
        AIRFOIL,
        DRIVAERML,
        OPENRADIOSS,
        HILIFTAEROML,
        NAFEMS_D1,
        NAFEMS_D2,
        NAFEMS_D3,
        NAFEMS_D4,
        NAFEMS_D5,
        NAFEMS_D6,
        AIRFRANS_FULL,
        AIRFRANS_SCARCE,
        AIRFRANS_AOA,
        AIRFRANS_REYNOLDS,
        VKI_LABELED,
        VKI_TRAIN_8,
        VKI_TRAIN_16,
        VKI_TRAIN_32,
        VKI_TRAIN_64,
        VKI_TRAIN_125,
        VKI_TRAIN_250,
        VKI_TRAIN_500,
        ROTOR_PN,
        ROTOR_TRAIN_8,
        ROTOR_TRAIN_16,
        ROTOR_TRAIN_32,
        ROTOR_TRAIN_64,
        ROTOR_TRAIN_125,
        ROTOR_TRAIN_250,
        ROTOR_TRAIN_500,
        AHMED_SCARCE,
        AHMED_SUPER_SCARCE,
        WINDSOR_SCARCE,
        WINDSOR_SUPER_SCARCE,
        BLENDED_GEOMETRY,
        BLENDED_SUPER_SCARCE,
        MIXINGTANK,
        MIXINGTANK_FULL_SAME_STEPS,
        MIXINGTANK_FULL_DT02,
    )
}


def is_plate_s1_benchmark(benchmark_id: str) -> bool:
    """Rescale tutorial + NAFEMS D1–D6 all score an S1 field (native or derived)."""
    return benchmark_id == "plate-with-hole" or benchmark_id.startswith("nafems-")


def get_benchmark_config(benchmark_id: str) -> BenchmarkEvalConfig:
    cfg = BENCHMARK_EVAL_CONFIG.get(benchmark_id)
    if cfg is None:
        raise ValueError(f"Unknown benchmarkId: {benchmark_id}")
    return cfg


def expected_metric_names(benchmark_id: str) -> tuple[str, ...]:
    cfg = get_benchmark_config(benchmark_id)
    names: list[str] = []
    names.extend(m.metric_name for m in cfg.scalar_metrics)
    names.extend(m.metric_name for m in cfg.field_metrics)
    return tuple(names)
