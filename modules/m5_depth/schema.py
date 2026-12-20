"""
M5 — the single response contract.

Stage 6 of the M5 v4 pipeline (plan section 10). Three consumers previously
disagreed about what M5 returns:

    backend/app/pipeline/schemas.py:66-76   DepthEstimationInfo
    modules/m5_depth_estimation/frontend/M5DepthRenderer.tsx:18-23
    modules/m5_depth/depth_estimator.py     (what was actually returned)

The first two asked for ``max_deformation_depth_mm`` / ``total_volume_cm3`` /
``num_damages_measured`` / ``per_damage`` / ``active_methods``; the third
returned ``analyses`` / ``vehicle_level_internal_damage_risk`` and none of
them. The per-module demo therefore rendered "0.00 mm" for every request.

:func:`build_m5_response` emits **both** families from one place, so the
contract cannot drift again, and :mod:`backend.tests.test_m5_contract` asserts
that every key any consumer reads is present.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .features import Measurement, worst_grade
from .m5_config import M5DepthSource, M5Grade, M5MeasurementConfig as Meas

MODULE_ID = "M5"
MODULE_VERSION = "4.0.0"

# Keys the individual-module renderer (M5DepthRenderer.tsx) reads. Asserted by
# the contract test; if you add a renderer key, add it here too.
RENDERER_KEYS = (
    "method",
    "inference_time_ms",
    "max_deformation_depth_mm",
    "total_volume_cm3",
    "num_damages_measured",
    "per_damage",
    "active_methods",
    "measurement_grade",
    "measurement_warnings",
    "max_deformation_interval_mm",
    "internal_damage_risk",
    "damages_used",
)

# Keys backend/app/pipeline/schemas.DepthEstimationInfo declares.
SCHEMA_KEYS = (
    "method",
    "depth_map_path",
    "depth_colorized_path",
    "point_cloud_path",
    "total_volume_cm3",
    "max_deformation_depth_mm",
    "num_views_used",
    "num_damages_measured",
    "per_damage",
    "active_methods",
)


def _round(value: Optional[float], digits: int = 3) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def per_damage_entry(m: Measurement) -> Dict[str, Any]:
    """One row of ``per_damage``, shaped to satisfy both consumers.

    ``backend/app/pipeline/schemas.DepthDamageInfo`` requires
    damage_index / damage_type / part / deformation_depth_mm /
    damage_volume_cm3 / mean_depth_mm / max_depth_mm / affected_area_mm2 as
    floats, so those are always numeric. The v4 additions (interval, grade,
    confidence, warnings) ride alongside them for the frontend.
    """
    lo, hi = m.interval_mm
    depth = _round(m.deformation_depth_mm)
    published = depth is not None

    return {
        # --- DepthDamageInfo contract: always numeric --------------------
        "damage_index": int(m.index),
        "damage_type": str(m.damage_type),
        "part": str(m.part_name),
        "deformation_depth_mm": float(depth or 0.0),
        "damage_volume_cm3": float(_round(m.damage_volume_cm3) or 0.0),
        "mean_depth_mm": float(_round(m.mean_deformation_mm) or 0.0),
        "max_depth_mm": float(depth or 0.0),
        "affected_area_mm2": float(_round(m.affected_area_mm2, 1) or 0.0),
        # --- v4 additions -------------------------------------------------
        "interval_mm": [None, None] if not published else [_round(lo, 2), _round(hi, 2)],
        "sigma_total_mm": _round(m.sigma_total_mm),
        "grade": m.grade,
        "published": published,
        "confidence": _round(m.confidence, 4),
        "num_pixels": int(m.num_pixels),
        "num_reference_pixels": int(m.num_reference_pixels),
        "reference_depth_m": _round(m.reference_depth_m, 4),
        "sigma_abs_m": _round(m.sigma_abs_m, 4),
        "cross_section_profile": getattr(m, "cross_section_profile", []),
        "features": dict(m.features),
        "warnings": list(m.warnings),
    }


def build_m5_response(
    measurements: Sequence[Measurement],
    *,
    depth_source: str,
    depth_method: str,
    active_methods: Sequence[str],
    internal_damage: Optional[Dict[str, Any]] = None,
    depth_map_path: Optional[str] = None,
    depth_colorized_path: Optional[str] = None,
    images: Optional[Dict[str, Optional[str]]] = None,
    damages: Optional[List[Dict[str, Any]]] = None,
    damages_used: int = 0,
    inference_time_ms: float = 0.0,
    stage_timings_ms: Optional[Dict[str, float]] = None,
    warnings: Optional[List[str]] = None,
    status: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the one M5 response object (plan section 10)."""
    measurements = list(measurements or [])
    published = [m for m in measurements if m.measured and m.deformation_depth_mm is not None]

    total_volume = float(sum(m.damage_volume_cm3 or 0.0 for m in published))
    max_depth = max((m.deformation_depth_mm or 0.0) for m in published) if published else 0.0

    # The interval that belongs to the reported maximum.
    if published:
        peak = max(published, key=lambda m: m.deformation_depth_mm or 0.0)
        lo, hi = peak.interval_mm
        peak_interval: List[Optional[float]] = [_round(lo, 2), _round(hi, 2)]
        overall_grade = peak.grade
    else:
        peak_interval = [None, None]
        overall_grade = M5Grade.QUALITATIVE if measurements else M5Grade.UNAVAILABLE

    # M5's stated grade is its weakest link, not its best (plan §8.3).
    all_grades = [m.grade for m in measurements] or [overall_grade]
    overall_grade = worst_grade(all_grades)

    warn: List[str] = list(warnings or [])
    for m in measurements:
        for w in m.warnings:
            if w and w not in warn:
                warn.append(w)

    internal = dict(internal_damage or {})
    # The current internal-component score is a deterministic weighted
    # heuristic without an inspected ground-truth calibration set. Keep the
    # legacy numeric value for downstream compatibility, but label it as an
    # inspection-priority index and suppress binary classification claims.
    raw_analyses = internal.get("analyses", [])
    analyses: List[Dict[str, Any]] = []
    for raw in raw_analyses if isinstance(raw_analyses, list) else []:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        prediction = item.get("internal_damage_prediction")
        if isinstance(prediction, dict):
            prediction = dict(prediction)
            score = prediction.pop("probability", None)
            prediction.pop("has_internal_damage", None)
            prediction.pop("binary_label", None)
            prediction["risk_index"] = score
            prediction["assessment_status"] = "manual_review_recommended"
            prediction["score_semantics"] = "uncalibrated_heuristic_priority_index_not_probability"
            item["internal_damage_prediction"] = prediction
        analyses.append(item)

    resp: Dict[str, Any] = {
        # ── identity / status ────────────────────────────────────────────
        "module_id": MODULE_ID,
        "module_version": MODULE_VERSION,
        "status": status
        or ("success" if depth_source != M5DepthSource.UNAVAILABLE else "degraded"),
        # ``method`` must be truthful: never claim the primary engine when a
        # fallback produced the numbers (plan section 8.5).
        "method": depth_method,
        "depth_source": depth_source,
        "scale_source": None,          # filled in by the caller (W08)
        # ── DepthEstimationInfo / renderer contract ──────────────────────
        "depth_map_path": depth_map_path,
        "depth_colorized_path": depth_colorized_path,
        "point_cloud_path": None,
        "total_volume_cm3": round(total_volume, 3),
        "max_deformation_depth_mm": round(max_depth, 3),
        "num_views_used": 0,
        "num_damages_measured": len(published),
        "per_damage": [per_damage_entry(m) for m in measurements],
        "active_methods": list(active_methods),
        # ── v4 honesty fields ────────────────────────────────────────────
        "max_deformation_interval_mm": peak_interval,
        "measurement_grade": overall_grade,
        "measurement_warnings": warn,
        "deformations_published": len(published),
        # ── internal-damage risk (unchanged for M6) ──────────────────────
        "analyses": analyses,
        "vehicle_level_internal_damage_risk": internal.get("vehicle_level_internal_damage_risk", 0.0),
        "has_internal_damage_detected": None,
        "binary_classification": {
            "has_internal_damage": None,
            "label": "REVIEW_REQUIRED",
            "threshold": None,
            "confidence": None,
        },
        "internal_damage_risk": internal.get("vehicle_level_internal_damage_risk", 0.0),
        "internal_damage_risk_semantics": "uncalibrated_heuristic_priority_index_not_probability",
        "internal_damage_probability_calibrated": False,
        "internal_damage_assessment": "review_indicator_only",
        "risk_level": internal.get("risk_level", "LOW"),
        # ── passthrough for M6 ───────────────────────────────────────────
        "damages": damages if damages is not None else internal.get("damages", []),
        "damages_used": int(damages_used),
        # ── performance ──────────────────────────────────────────────────
        "inference_time_ms": round(float(inference_time_ms), 1),
        "stage_timings_ms": dict(stage_timings_ms or {}),
    }

    # ── visualisations ────────────────────────────────────────────────────
    for key, value in (images or {}).items():
        resp[key] = value

    return resp


def missing_keys(response: Dict[str, Any], required: Sequence[str]) -> List[str]:
    """Utility used by the contract test and by health checks."""
    return [k for k in required if k not in response]
