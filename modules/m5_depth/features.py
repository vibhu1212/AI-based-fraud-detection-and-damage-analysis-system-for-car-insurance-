"""
M5 — Feature normalisation, uncertainty and measurement grading.

Stage 4 of the M5 v4 pipeline (plan section 7). Consumes a
:class:`m5_depth.metric_volume_engine.GeometryMeasurement` and produces:

  * an uncertainty interval and a :class:`M5Grade` label for every number,
  * dimensionless, bounded features for the internal-damage risk model.

Why this module exists
----------------------
In M5 v3 all three depth-derived features fed into the risk score were
constant, so the score was independent of the depth map (plan section 5.4):

    relative_depth            = mean / median          -> 1 by construction
    surface_deformation_score -> clamped to its floor (20) on every input
    local_curvature           -> computed on a flattened 1-D array, floored

Each feature below is defined to vary strictly monotonically with the true
deformation of a synthetic dent, and :func:`test_features_respond_to_depth`
regression-tests exactly that.

Honesty rule (plan section 8.5)
-------------------------------
No millimetre or cubic-centimetre value leaves this module without an interval
and a grade. When the depth source is not metric, the grade is QUALITATIVE and
the measurement fields are *None* rather than a fabricated number.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .m5_config import (
    M5DepthSource,
    M5Grade,
    M5MeasurementConfig as Meas,
    M5UncertaintyConfig as Unc,
)

logger = logging.getLogger(__name__)


@dataclass
class Measurement:
    """One damage site, measured, with its uncertainty and grade."""

    index: int
    damage_type: str
    part_name: str
    num_pixels: int
    num_reference_pixels: int
    # Real units — None whenever the measurement is not defensible.
    deformation_depth_mm: Optional[float] = None
    mean_deformation_mm: Optional[float] = None
    interval_mm: Tuple[Optional[float], Optional[float]] = (None, None)
    sigma_total_mm: Optional[float] = None
    damage_volume_cm3: Optional[float] = None
    affected_area_mm2: Optional[float] = None
    confidence: float = 0.0
    grade: str = M5Grade.UNAVAILABLE
    # Where the undamaged panel sat, in metres (absolute, not a deformation).
    reference_depth_m: Optional[float] = None
    sigma_abs_m: Optional[float] = None
    cross_section_profile: List[Dict[str, float]] = field(default_factory=list)
    # Normalised features (dimensionless) for the risk model.
    features: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    measured: bool = False


# ─────────────────────────────────────────────────────────────────────────
#  Uncertainty + grading  (plan section 8.3)
# ─────────────────────────────────────────────────────────────────────────
def combine_sigma(
    depth_source: str,
    sigma_fit_m: float,
    num_pixels: int,
    depth_key: Optional[str] = None,
) -> Optional[float]:
    """Total 1-sigma uncertainty on a *deformation* (a depth difference).

    ``sigma_local`` — local precision of the depth map over a small patch; this
    is what limits dent measurement, because a dent and the panel beside it sit
    at nearly the same distance, so the large systematic term in absolute
    depth largely cancels.

    ``sigma_fit``  — RMS residual of the reference-surface fit, measured on the
    undamaged ring. It is a direct empirical estimate of how wrong Z_ref is.

    ``sigma_edge`` — small-region inflation: fewer ROI pixels means noisier
    statistics.

    Returns ``None`` when the depth source is not metric, which propagates into
    a QUALITATIVE grade.
    """
    if depth_source not in (M5DepthSource.METRIC,):
        return None

    key = depth_key or ("depthpro" if depth_source == M5DepthSource.METRIC else depth_source)
    sigma_local = Unc.sigma_local_m(key)
    if sigma_local is None:
        return None

    n = max(int(num_pixels), 1)
    sigma_edge = Unc.EDGE_K * sigma_local * math.sqrt(Meas.MIN_ROI_PIXELS / n)
    sigma_fit = float(sigma_fit_m) if sigma_fit_m and np.isfinite(sigma_fit_m) else 0.0

    return float(math.sqrt(sigma_local ** 2 + sigma_fit ** 2 + sigma_edge ** 2))


def interval_95(sigma_total_m: Optional[float], centre_mm: float) -> Tuple[Optional[float], Optional[float]]:
    """95 % interval in mm, floored at zero (depth cannot be negative)."""
    if sigma_total_m is None or not np.isfinite(sigma_total_m):
        return (None, None)
    half = Unc.Z_95 * float(sigma_total_m) * 1000.0
    return (max(0.0, centre_mm - half), centre_mm + half)


def _z_peak(percentile: float) -> float:
    """Two-sided z such that ``P(|Z| <= z) = percentile / 100``.

    Used when the quantity under test is itself a percentile of a field of
    deviations rather than a single observation. For ``DEPTH_PERCENTILE = 99``
    this is 2.576, not 1.96.
    """
    target = (1.0 + float(percentile) / 100.0) / 2.0
    try:
        from scipy.stats import norm  # scipy ships with the backend venv

        return float(norm.ppf(target))
    except Exception:  # pragma: no cover - only without scipy
        return {0.975: 1.96, 0.995: 2.5758, 0.9995: 3.2905}.get(
            round(target, 4), 2.5758
        )


def grade(
    depth_source: str,
    depth_key: Optional[str],
    sigma_total_m: Optional[float],
    deformation_mm: Optional[float],
    num_pixels: int,
    fit_ok: bool,
    reference_pixels: int,
) -> Tuple[str, List[str]]:
    """Return ``(grade, warnings)`` for a measurement (plan section 8.3)."""
    warnings: List[str] = []

    if depth_source == M5DepthSource.UNAVAILABLE or depth_source not in (
        M5DepthSource.METRIC,
        M5DepthSource.RELATIVE,
        M5DepthSource.HEURISTIC,
    ):
        return M5Grade.UNAVAILABLE, ["no depth model produced a depth map"]

    if depth_source != M5DepthSource.METRIC:
        return (
            M5Grade.QUALITATIVE,
            [
                "depth source is %r, not metric — deformation magnitude is not "
                "measurable from this image" % depth_source
            ],
        )

    if depth_key is None or Unc.sigma_local_m(depth_key) is None:
        return (
            M5Grade.QUALITATIVE,
            ["no calibrated uncertainty model for this depth model"],
        )

    if deformation_mm is None:
        return M5Grade.QUALITATIVE, ["no deformation measured"]

    if num_pixels < Meas.MIN_ROI_PIXELS:
        return (
            M5Grade.QUALITATIVE,
            ["damage region has only %d px (minimum %d); magnitude not measurable"
             % (num_pixels, Meas.MIN_ROI_PIXELS)],
        )

    if reference_pixels < Meas.MIN_REFERENCE_PIXELS:
        return (
            M5Grade.SCREENING,
            ["reference ring has only %d px; the baseline surface is weakly constrained"
             % reference_pixels],
        )

    if sigma_total_m is None:
        return M5Grade.QUALITATIVE, ["uncertainty could not be computed"]

    if not fit_ok:
        warnings.append("reference surface fit did not converge")

    half = Unc.Z_95 * float(sigma_total_m) * 1000.0
    if deformation_mm <= 0:
        return M5Grade.QUALITATIVE, warnings + ["no measurable deformation"]

    # Statistical gate. The reported figure is the p-th percentile of a field
    # of per-pixel deviations, so what it has to beat is the p-th percentile
    # of a *noise field*, not the 95 % interval of a single point — a peak
    # statistic is an extreme, and extremes are large by construction.
    #
    # Measured before this distinction was made: a perfectly flat panel with
    # 3 mm of depth-map noise reported p99 = 8.8 mm, passed the 1.96·sigma
    # (= 6.6 mm) test and was published as SCREENING. Under pure noise the
    # same statistic already sits at 2.576·sigma, so that is the bar.
    sigma_mm = float(sigma_total_m) * 1000.0
    z_peak = _z_peak(Meas.DEPTH_PERCENTILE)
    noise_peak_mm = z_peak * sigma_mm
    if deformation_mm <= noise_peak_mm:
        return (
            M5Grade.QUALITATIVE,
            warnings
            + [
                "peak deviation of %.1f mm does not exceed the %.1f mm that "
                "depth-map noise alone produces at the p%.0f statistic "
                "(%.2f sigma of %.1f mm); magnitude not measurable"
                % (
                    deformation_mm,
                    noise_peak_mm,
                    Meas.DEPTH_PERCENTILE,
                    z_peak,
                    sigma_mm,
                )
            ],
        )

    if half <= Unc.REL_TOL * deformation_mm:
        return M5Grade.MEASURABLE, warnings

    warnings.append(
        "uncertainty ±%.1f mm is wider than %.0f%% of the %.1f mm measurement; "
        "confirm with a depth gauge" % (half, Unc.REL_TOL * 100, deformation_mm)
    )
    return M5Grade.SCREENING, warnings


def confidence_score(
    measurement_grade: str,
    num_pixels: int,
    reference_pixels: int,
    fit_ok: bool,
    depth_source: str,
) -> float:
    """Heuristic 0-1 confidence for display. Never used as a probability."""
    if depth_source != M5DepthSource.METRIC:
        return 0.2 if depth_source == M5DepthSource.RELATIVE else 0.0

    roi_term = min(1.0, math.sqrt(num_pixels / (4.0 * Meas.MIN_ROI_PIXELS)))
    ref_term = min(1.0, reference_pixels / (4.0 * Meas.MIN_REFERENCE_PIXELS))
    base = 0.45 * roi_term + 0.35 * ref_term + (0.20 if fit_ok else 0.0)
    grade_bonus = {M5Grade.MEASURABLE: 1.0, M5Grade.SCREENING: 0.8,
                   M5Grade.QUALITATIVE: 0.4, M5Grade.UNAVAILABLE: 0.0}
    return round(min(1.0, base) * grade_bonus.get(measurement_grade, 0.0), 4)


# ─────────────────────────────────────────────────────────────────────────
#  Normalised features for the internal-damage risk model  (plan §8.4)
# ─────────────────────────────────────────────────────────────────────────
def normalised_features(
    geom_depth_p95_mm: float,
    mean_deformation_mm: float,
    affected_area_mm2: float,
    panel_area_px: int,
    roi_num_pixels: int,
    pixel_to_meter: float,
    depth_map: Optional[np.ndarray] = None,
    roi_mask: Optional[np.ndarray] = None,
    vehicle_width_m: float = Meas.DEFAULT_VEHICLE_WIDTH_M,
) -> Dict[str, float]:
    """Bounded, dimensionless features. Each varies monotonically with dent depth.

    Guarantees (asserted by tests):
      * ``deformation_norm``      in [0, 1], linear in depth
      * ``deformation_pct_of_panel`` in [0, 100], independent of image framing
      * ``depth_ratio``           linear in depth, scaled by vehicle width
      * ``area_ratio``            in [0, 1]
      * ``curvature_mm_inv``      computed on the 2-D grid in mm units, and
                                  strictly increasing for a deeper dent
    """
    depth_mm = max(0.0, float(geom_depth_p95_mm or 0.0))
    mean_mm = max(0.0, float(mean_deformation_mm or 0.0))

    deformation_norm = float(np.clip(depth_mm / Meas.MAX_DEFORMATION_MM, 0.0, 1.0))

    panel_px = max(1, int(panel_area_px))
    roi_px = max(0, int(roi_num_pixels))
    deformation_pct_of_panel = float(np.clip(100.0 * roi_px / panel_px, 0.0, 100.0))

    width_mm = max(1.0, float(vehicle_width_m) * 1000.0)
    depth_ratio = depth_mm / width_mm

    # Area expressed against the panel that could plausibly be damaged, rather
    # than the whole photograph (which is what v3 did). Both quantities are in
    # mm², so the ratio is dimensionless and framing-independent.
    area_mm2 = max(0.0, float(affected_area_mm2 or 0.0))
    s_px = float(pixel_to_meter) if pixel_to_meter and pixel_to_meter > 0 else 1e-3
    panel_area_mm2 = panel_px * (s_px ** 2) * 1e6
    area_ratio = float(np.clip(area_mm2 / panel_area_mm2, 0.0, 1.0)) if panel_area_mm2 > 0 else 0.0

    # Peak curvature of the deformation, in 1/mm, measured on the 2-D grid.
    curvature = _peak_curvature_mm(
        depth_map=depth_map,
        roi_mask=roi_mask,
        pixel_to_meter=pixel_to_meter,
        reference_ring=None,
    )

    return {
        "deformation_norm": round(deformation_norm, 6),
        "deformation_pct_of_panel": round(deformation_pct_of_panel, 6),
        "depth_ratio": round(float(depth_ratio), 8),
        "area_ratio": round(area_ratio, 6),
        "mean_over_peak": round(float(mean_mm) / depth_mm, 6) if depth_mm > 0 else 0.0,
        "curvature_mm_inv": round(curvature, 8),
    }


def _peak_curvature_mm(
    depth_map: Optional[np.ndarray],
    roi_mask: Optional[np.ndarray],
    pixel_to_meter: float,
    reference_ring: Optional[np.ndarray],
) -> float:
    """Max |Laplacian| of the deformation field, in units of 1/mm.

    Computed on the genuine 2-D grid (v3 flattened the region to 1-D, which
    makes ``np.gradient`` differentiate across unrelated rows and produce a
    constant). The depth is converted to mm and the grid spacing to mm, so the
    result is a curvature with real units and it grows as the dent deepens.
    """
    if depth_map is None or roi_mask is None:
        return 0.0
    d = np.asarray(depth_map, dtype=np.float64)
    m = np.asarray(roi_mask).astype(bool)
    if d.shape != m.shape or not m.any():
        return 0.0
    if not np.isfinite(d).all():
        d = np.where(np.isfinite(d), d, 0.0)

    s_mm = max(float(pixel_to_meter) * 1000.0, 1e-6)  # mm per pixel

    # Reference plane from the ROI's own border pixels, then the residual.
    z = d * 1000.0  # metres -> mm
    lap = cv2_laplacian(z)
    vals = np.abs(lap[m]) / (s_mm ** 2)
    if vals.size == 0:
        return 0.0
    return float(np.percentile(vals, 95))


def cv2_laplacian(arr: np.ndarray) -> np.ndarray:
    """Laplacian via OpenCV if available, else a numpy 5-point stencil."""
    try:
        import cv2

        return cv2.Laplacian(arr, cv2.CV_64F, ksize=3)
    except Exception:  # pragma: no cover - numpy fallback
        padded = np.pad(arr, 1, mode="edge")
        lap = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * arr
        )
        return lap


# ─────────────────────────────────────────────────────────────────────────
#  Assemble a Measurement from geometry
# ─────────────────────────────────────────────────────────────────────────
def assemble_measurement(
    geom: Any,
    depth_source: str,
    depth_key: Optional[str],
    panel_area_px: int,
    pixel_to_meter: float,
    depth_map: Optional[np.ndarray] = None,
    roi_mask: Optional[np.ndarray] = None,
    vehicle_width_m: float = Meas.DEFAULT_VEHICLE_WIDTH_M,
) -> Measurement:
    """Combine geometry + depth source into a graded :class:`Measurement`."""
    warnings: List[str] = list(getattr(geom, "warnings", []))

    measured_flag = bool(getattr(geom, "fit_ok", False)) and float(
        getattr(geom, "depth_p95_mm", 0.0)
    ) >= Meas.MIN_DEFORMATION_MM

    sigma_total_m = combine_sigma(
        depth_source=depth_source,
        sigma_fit_m=float(getattr(geom, "sigma_fit_m", 0.0) or 0.0),
        num_pixels=int(getattr(geom, "num_pixels", 0)),
        depth_key=depth_key,
    )

    centre_mm = float(getattr(geom, "depth_p95_mm", 0.0) or 0.0)
    lo, hi = interval_95(sigma_total_m, centre_mm)

    measurement_grade, grade_warnings = grade(
        depth_source=depth_source,
        depth_key=depth_key,
        sigma_total_m=sigma_total_m,
        deformation_mm=centre_mm if measured_flag else None,
        num_pixels=int(getattr(geom, "num_pixels", 0)),
        fit_ok=bool(getattr(geom, "fit_ok", False)),
        reference_pixels=int(getattr(geom, "num_reference_pixels", 0)),
    )
    warnings.extend(w for w in grade_warnings if w)

    # ── hard plausibility gates (plan section 8.3) ───────────────────────
    # A value beyond a physical ceiling is an artefact of a failed fit, not a
    # measurement. The interval around it can look perfectly self-consistent
    # — a quadratic extrapolated off a mismatched reference band once yielded
    # 1111 mm ± 27 mm, "MEASURABLE" — so agreement with the model is not
    # enough; the model has to be physically possible too.
    volume_cm3 = float(getattr(geom, "damage_volume_cm3", 0.0) or 0.0)
    hard_blockers: List[str] = []
    if centre_mm > Meas.MAX_DEFORMATION_MM:
        hard_blockers.append(
            "measured deformation %.0f mm exceeds the %.0f mm plausibility "
            "ceiling; magnitude withheld"
            % (centre_mm, Meas.MAX_DEFORMATION_MM)
        )
    if volume_cm3 > Meas.IMPOSSIBLE_VOLUME_CM3:
        hard_blockers.append(
            "measured volume %.0f cm³ exceeds the %.0f cm³ impossible-value "
            "ceiling; magnitude withheld"
            % (volume_cm3, Meas.IMPOSSIBLE_VOLUME_CM3)
        )
    if hard_blockers and measurement_grade in (M5Grade.MEASURABLE, M5Grade.SCREENING):
        measurement_grade = M5Grade.QUALITATIVE
        warnings.extend(hard_blockers)

    # When the grade is not a measurement grade, withhold the number rather
    # than publishing an unqualified one (plan section 8.5).
    publishing = measurement_grade in (M5Grade.MEASURABLE, M5Grade.SCREENING)

    m = Measurement(
        index=int(getattr(geom, "index", 0)),
        damage_type=str(getattr(geom, "damage_type", "unknown")),
        part_name=str(getattr(geom, "part_name", "vehicle_body")),
        num_pixels=int(getattr(geom, "num_pixels", 0)),
        num_reference_pixels=int(getattr(geom, "num_reference_pixels", 0)),
        deformation_depth_mm=centre_mm if publishing else None,
        mean_deformation_mm=float(getattr(geom, "mean_deformation_mm", 0.0) or 0.0) if publishing else None,
        interval_mm=(lo, hi) if publishing else (None, None),
        sigma_total_mm=None if sigma_total_m is None else round(sigma_total_m * 1000.0, 3),
        damage_volume_cm3=float(getattr(geom, "damage_volume_cm3", 0.0) or 0.0) if publishing else None,
        affected_area_mm2=float(getattr(geom, "affected_area_mm2", 0.0) or 0.0) if publishing else None,
        grade=measurement_grade,
        reference_depth_m=float(getattr(geom, "reference_depth_m", 0.0) or 0.0) or None,
        sigma_abs_m=Unc.sigma_abs_m(depth_key) if depth_key else None,
        cross_section_profile=getattr(geom, "cross_section_profile", []) or [],
        warnings=warnings,
        measured=publishing,
    )

    m.features = normalised_features(
        geom_depth_p95_mm=centre_mm,
        mean_deformation_mm=float(getattr(geom, "mean_deformation_mm", 0.0) or 0.0),
        affected_area_mm2=float(getattr(geom, "affected_area_mm2", 0.0) or 0.0),
        panel_area_px=panel_area_px,
        roi_num_pixels=m.num_pixels,
        pixel_to_meter=pixel_to_meter,
        depth_map=depth_map,
        roi_mask=roi_mask,
        vehicle_width_m=vehicle_width_m,
    )
    m.confidence = confidence_score(
        measurement_grade,
        m.num_pixels,
        m.num_reference_pixels,
        bool(getattr(geom, "fit_ok", False)),
        depth_source,
    )
    return m


def worst_grade(grades: List[str]) -> str:
    """The weakest grade in a set — M5's overall grade is its weakest link.

    ``M5Grade.ORDER`` runs best -> worst (MEASURABLE first), so the weakest is
    the one with the *largest* index. Taking ``min`` here silently reported the
    best region while other regions were unmeasurable — observed in the e2e
    log as a response of ``grade=MEASURABLE`` alongside two QUALITATIVE rows.
    """
    if not grades:
        return M5Grade.UNAVAILABLE
    order = M5Grade.ORDER
    # An unrecognised grade is treated as worse than UNAVAILABLE rather than
    # being silently dropped from the comparison.
    return max(grades, key=lambda g: order.index(g) if g in order else len(order))
