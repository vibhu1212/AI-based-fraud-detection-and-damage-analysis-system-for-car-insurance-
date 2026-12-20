"""M5 — 3D Damage Depth Estimation: measurement, contract and honesty tests.

Run with the rest of the suite:

    cd backend && ./venv/bin/python -m pytest tests/ -q -p no:warnings

What is covered, and why each of these is here
-----------------------------------------------
``roi``/``metric_volume_engine``/``features``/``schema`` are imported through
their **backend import path** (``app.services.*``), not the ``m5_depth``
package path, because production reaches M5 through the symlinks in
``backend/app/services/``. A new M5 source file without a matching symlink
imports fine from ``modules/`` and then dies in the pipeline with
``ModuleNotFoundError`` — which is exactly what happened when ``roi.py`` was
added.

The geometry tests build the depth map analytically, so the true deformation
is known and every assertion is a check against ground truth rather than
against the implementation's own output.

The honesty tests are the point of the exercise: a figure that cannot be
distinguished from noise, or that exceeds what is physically possible, must
leave this module *unpublished* — not published with a confident interval.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

# ── backend import path (this is how production reaches M5) ───────────────
from app.services import m5_config
from app.services.features import (
    Measurement,
    assemble_measurement,
    grade,
    normalised_features,
    worst_grade,
)
from app.services.m5_config import M5DepthSource, M5Grade, M5MeasurementConfig as Meas
from app.services.metric_volume_engine import MetricVolumeCalculator
from app.services.roi import build_damage_roi
from app.services.schema import (
    MODULE_ID,
    MODULE_VERSION,
    RENDERER_KEYS,
    SCHEMA_KEYS,
    build_m5_response,
    missing_keys,
    per_damage_entry,
)

# ─────────────────────────────────────────────────────────────────────────
#  Synthetic scene
# ─────────────────────────────────────────────────────────────────────────
H = W = 400
S_PX = 0.0015                 # metres per pixel, as s_px = Z / f would give
PANEL_Z = 1.5                 # panel distance, metres
DENT_CENTRE = (200.0, 200.0)
DENT_SIGMA_PX = 25.0          # narrow enough that its skirt stays off the ring


def make_depth(
    dent_mm: float,
    noise_mm: float = 0.0,
    seed: int = 0,
    step_m: float = 0.0,
    panel_curvature: float = 4e-7,
) -> np.ndarray:
    """Metric depth (metres) of a panel with an optional gaussian dent.

    The panel carries a gentle quadratic curvature so the reference-surface
    fit has real work to do; ``step_m`` injects a depth discontinuity, which
    is how a reference band that wraps a window edge or the ground looks.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    z = PANEL_Z + panel_curvature * ((xx - W / 2) ** 2 + (yy - H / 2) ** 2)
    if dent_mm:
        r2 = (xx - DENT_CENTRE[0]) ** 2 + (yy - DENT_CENTRE[1]) ** 2
        z = z + (dent_mm / 1000.0) * np.exp(-r2 / (2.0 * DENT_SIGMA_PX ** 2))
    if step_m:
        z = np.where(xx > 250, z + step_m, z)
    if noise_mm:
        z = z + rng.normal(0.0, noise_mm / 1000.0, size=z.shape)
    return z.astype(np.float64)


def circle_polygon(cx: float, cy: float, r: float, n: int = 24) -> list:
    pts = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        pts += [cx + r * math.cos(a), cy + r * math.sin(a)]
    return pts


DAMAGE = {
    "damage_type": "dent",
    "part": "front_left_door",
    "part_name": "front_left_door",
    "bounding_box": [140.0, 140.0, 260.0, 260.0],
    "polygon": circle_polygon(*DENT_CENTRE, 60.0),
}
ROI = build_damage_roi((H, W), DAMAGE, part_mask=None, vehicle_bbox=None, index=0)


def measure(depth_map, roi=ROI, s_px: float = S_PX, depth_source: str | None = None):
    """Run the real measurement path: geometry -> features."""
    geom = MetricVolumeCalculator().measure_damage(depth_map, roi, pixel_to_meter=s_px)
    m = assemble_measurement(
        geom,
        depth_source=depth_source or M5DepthSource.METRIC,
        depth_key="depthpro",
        panel_area_px=roi.panel_area_px,
        pixel_to_meter=s_px,
        depth_map=depth_map,
        roi_mask=roi.mask,
    )
    return geom, m


def _geometry(depth_map, roi=ROI, s_px: float = S_PX):
    return MetricVolumeCalculator().measure_damage(depth_map, roi, pixel_to_meter=s_px)


# ─────────────────────────────────────────────────────────────────────────
#  1. Wiring: production reaches M5 through backend/app/services symlinks
# ─────────────────────────────────────────────────────────────────────────
def test_every_m5_source_is_reachable_through_the_backend_package():
    """Guards the defect that would make a green suite fail in the pipeline.

    ``depth_estimator`` does ``from .roi import ...``. That resolves to
    ``app.services.roi``, which exists only because of a symlink. Adding an M5
    file without the symlink imports cleanly from ``modules/`` and then raises
    ``ModuleNotFoundError`` the moment the pipeline runs M5.
    """
    import app.services.features  # noqa: F401
    import app.services.metric_volume_engine  # noqa: F401
    import app.services.roi  # noqa: F401
    import app.services.schema  # noqa: F401
    import app.services.service  # noqa: F401
    from app.services.depth_estimator import DepthEstimator  # noqa: F401


def test_module_identity_is_stable():
    assert MODULE_ID == "M5"
    assert MODULE_VERSION == "4.0.0"


def test_scale_calibration_is_off_by_default():
    """A metric model must not be rescaled by an assumed focal length."""
    assert m5_config.M5ScaleConfig.ENABLE_VEHICLE_SCALE_CALIBRATION is False


# ─────────────────────────────────────────────────────────────────────────
#  2. Geometry against ground truth
# ─────────────────────────────────────────────────────────────────────────
def test_roi_and_reference_ring_are_populated():
    assert ROI.used_polygon is True
    assert ROI.area_px >= Meas.MIN_ROI_PIXELS
    assert ROI.ring_px >= Meas.MIN_REFERENCE_PIXELS
    assert ROI.is_measurable_geometry is True
    assert ROI.warnings == []


@pytest.mark.parametrize("true_mm", [10, 20, 40, 60, 80])
def test_known_dents_are_recovered_within_tolerance(true_mm):
    """Track the true deformation monotonically and without an order-of-
    magnitude error. v3 understated by ~444x because it divided a millimetre
    quantity by an image-plane scale."""
    geom, _ = measure(make_depth(float(true_mm)))

    assert geom.fit_ok is True
    assert geom.depth_p95_mm > 0
    assert 0.70 * true_mm <= geom.depth_p95_mm <= 1.15 * true_mm, (
        f"true {true_mm} mm -> measured {geom.depth_p95_mm:.2f} mm"
    )


def test_recovery_is_monotonic_in_true_depth():
    measured = [
        _geometry(make_depth(float(d))).depth_p95_mm for d in (10, 20, 40, 60, 80)
    ]
    assert all(b > a for a, b in zip(measured, measured[1:])), measured


@pytest.mark.parametrize("true_mm", [10, 20, 40])
def test_truth_lies_inside_the_reported_interval(true_mm):
    """For moderate dents the 95 % interval covers the known truth."""
    _, m = measure(make_depth(float(true_mm)))
    lo, hi = m.interval_mm
    assert lo is not None and hi is not None, m.warnings
    assert lo <= true_mm <= hi, f"{true_mm} not in [{lo}, {hi}]"


def test_flat_panel_publishes_no_magnitude():
    """No deformation + no noise must not yield a millimetre figure."""
    geom, m = measure(make_depth(0.0))

    assert geom.depth_p95_mm == pytest.approx(0.0, abs=1e-6)
    assert geom.damage_volume_cm3 == pytest.approx(0.0, abs=1e-6)
    assert m.grade in (M5Grade.QUALITATIVE, M5Grade.UNAVAILABLE)
    assert m.measured is False
    assert m.deformation_depth_mm is None
    assert any("noise floor" in w for w in m.warnings)


def test_flat_panel_with_depth_noise_still_publishes_nothing():
    """The regression this gate exists for.

    A flat panel perturbed by 3 mm of depth-map noise has a p99 deviation of
    ~8.8 mm. The old gate compared that peak against a *point-wise* 1.96 sigma
    (= 6.6 mm), decided it was significant, and published it as SCREENING.
    A peak statistic has to be compared against the same percentile of the
    noise distribution, which for p99 is 2.576 sigma.
    """
    geom, m = measure(make_depth(0.0, noise_mm=3.0, seed=7))

    assert m.measured is False, (
        f"pure noise published as {m.grade}: {m.deformation_depth_mm} mm"
    )
    assert m.grade == M5Grade.QUALITATIVE
    assert m.deformation_depth_mm is None
    assert any("does not exceed" in w for w in m.warnings), m.warnings


def test_a_dent_is_still_found_next_to_the_noise():
    """The noise floor must not swallow real signal — 20 mm is far above it."""
    geom, m = measure(make_depth(20.0, noise_mm=3.0, seed=7))

    assert m.measured is True, m.warnings
    assert m.deformation_depth_mm is not None
    assert 12.0 <= m.deformation_depth_mm <= 30.0
    assert m.interval_mm[0] is not None and m.interval_mm[0] < m.deformation_depth_mm


# ─────────────────────────────────────────────────────────────────────────
#  3. Reference-surface validity
# ─────────────────────────────────────────────────────────────────────────
def test_reference_band_spanning_a_depth_step_is_refused():
    """A ring wrapping a window edge or the ground is not an undamaged panel.

    On real inputs healthy bands span 0.226-0.263 m of depth and failing ones
    0.875-1.005 m — a quadratic across a failing band once reported a 1111 mm
    "dent" as MEASURABLE with a +/-27 mm interval.
    """
    geom, m = measure(make_depth(20.0, step_m=0.80))

    assert geom.fit_ok is False
    assert geom.depth_p95_mm == 0.0
    assert any("not a single undamaged panel" in w for w in geom.warnings), geom.warnings
    assert m.measured is False
    assert m.deformation_depth_mm is None


def test_healthy_reference_band_passes_the_spread_gate():
    geom, _ = measure(make_depth(20.0))
    assert geom.fit_ok is True
    ring_z = make_depth(20.0)[ROI.ring.astype(bool)]
    spread = float(np.percentile(ring_z, 95) - np.percentile(ring_z, 5))
    assert spread <= Meas.MAX_REFERENCE_SPREAD_M, spread


def test_impossible_deformation_is_withheld_even_if_self_consistent():
    """Agreement with the model is not enough; the model must be possible."""
    geom, m = measure(make_depth(400.0))

    # The raw geometry reports the artefact...
    assert geom.depth_p95_mm > Meas.MAX_DEFORMATION_MM
    # ...but the measurement layer refuses to publish it.
    assert m.measured is False
    assert m.deformation_depth_mm is None
    assert m.grade == M5Grade.QUALITATIVE
    assert any("plausibility ceiling" in w for w in m.warnings), m.warnings


# ─────────────────────────────────────────────────────────────────────────
#  4. Units — the ~444x understatement must not come back
# ─────────────────────────────────────────────────────────────────────────
def test_image_plane_scale_never_touches_a_depth_term():
    """s_px converts pixels to millimetres; depth is already metric.

    Changing it must leave the depth figure untouched and rescale only the
    pixel-integrated quantities (both scale as s_px^2).
    """
    depth = make_depth(20.0)
    a = _geometry(depth, s_px=S_PX)
    b = _geometry(depth, s_px=S_PX * 10.0)

    assert a.depth_p95_mm == pytest.approx(b.depth_p95_mm, rel=1e-9)
    assert a.mean_deformation_mm == pytest.approx(b.mean_deformation_mm, rel=1e-9)
    assert b.affected_area_mm2 == pytest.approx(a.affected_area_mm2 * 100.0, rel=1e-6)
    assert b.damage_volume_cm3 == pytest.approx(a.damage_volume_cm3 * 100.0, rel=1e-6)


def test_reported_quantities_use_the_documented_units():
    depth = make_depth(20.0)
    geom = _geometry(depth)

    # metres in, millimetres out: the reference distance must stay metric.
    assert 1.0 < geom.reference_depth_m < 2.0, geom.reference_depth_m
    # mm out of the deformation, over a value that is physically plausible.
    assert Meas.MIN_DEFORMATION_MM <= geom.depth_p95_mm <= Meas.MAX_DEFORMATION_MM
    # mm^2: the area is the *deformed* footprint, so the unit check is that it
    # is a whole pixel count converted by exactly s_px^2 x 1e6, and that no
    # more pixels than the ROI itself were counted.
    px_count = geom.affected_area_mm2 / ((S_PX ** 2) * 1e6)
    assert abs(px_count - round(px_count)) < 1e-6, px_count
    assert 0 < round(px_count) <= ROI.area_px
    # cm^3 out of the volume: a 20 mm dent over ~1e4 px cannot be litres.
    assert 0.0 < geom.damage_volume_cm3 < Meas.MAX_VOLUME_CM3


def test_volume_is_zero_where_nothing_is_deformed():
    """With no noise there is nothing to integrate, and nothing is invented."""
    geom, _ = measure(make_depth(0.0))
    assert geom.damage_volume_cm3 == pytest.approx(0.0, abs=1e-6)
    assert geom.affected_area_mm2 == pytest.approx(0.0, abs=1e-6)


def test_residual_volume_from_noise_is_never_published():
    """``delta_m`` is an *absolute* deviation and so is strictly positive even
    where nothing is deformed: the geometry layer integrates whatever clears
    the noise floor, and on a flat panel that is pure noise (36 cm^3 here).
    The measurement layer is what must refuse to let it out."""
    geom, m = measure(make_depth(0.0, noise_mm=3.0, seed=7))

    assert geom.damage_volume_cm3 > 0.0
    assert m.measured is False
    assert m.damage_volume_cm3 is None
    assert m.affected_area_mm2 is None
    assert m.deformation_depth_mm is None


# ─────────────────────────────────────────────────────────────────────────
#  5. Features — v3 fed the risk model three constants
# ─────────────────────────────────────────────────────────────────────────
def _features_for(true_mm: float):
    depth = make_depth(float(true_mm))
    geom = _geometry(depth)
    return normalised_features(
        geom_depth_p95_mm=geom.depth_p95_mm,
        mean_deformation_mm=geom.mean_deformation_mm,
        affected_area_mm2=geom.affected_area_mm2,
        panel_area_px=ROI.panel_area_px,
        roi_num_pixels=geom.num_pixels,
        pixel_to_meter=S_PX,
        depth_map=depth,
        roi_mask=ROI.mask,
    )


def test_features_respond_to_true_depth():
    """Regression for the v3 defect: all three depth features were constant,
    so the risk score was independent of the depth map."""
    shallow = _features_for(10)
    deep = _features_for(60)

    assert shallow != deep, "features are constant across dent depths"
    assert deep["deformation_norm"] > shallow["deformation_norm"]
    assert deep["depth_ratio"] > shallow["depth_ratio"]
    assert deep["curvature_mm_inv"] > shallow["curvature_mm_inv"]


def test_features_are_bounded_and_dimensionless():
    f = _features_for(60)
    assert 0.0 <= f["deformation_norm"] <= 1.0
    assert 0.0 <= f["deformation_pct_of_panel"] <= 100.0
    assert 0.0 <= f["area_ratio"] <= 1.0
    assert f["mean_over_peak"] > 0.0
    for key, value in f.items():
        assert np.isfinite(value), f"{key} is not finite: {value}"


def test_curvature_is_computed_on_the_real_two_dimensional_grid():
    """v3 flattened the region to 1-D, so np.gradient differentiated across
    unrelated rows and returned a constant."""
    assert _features_for(80)["curvature_mm_inv"] > _features_for(10)["curvature_mm_inv"]


# ─────────────────────────────────────────────────────────────────────────
#  6. Grading and withholding
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "source",
    [M5DepthSource.RELATIVE, M5DepthSource.HEURISTIC, M5DepthSource.UNAVAILABLE],
)
def test_non_metric_depth_never_yields_millimetres(source):
    _, m = measure(make_depth(40.0), depth_source=source)
    assert m.measured is False, source
    assert m.deformation_depth_mm is None, source
    assert m.damage_volume_cm3 is None, source
    assert m.interval_mm == (None, None), source
    assert m.grade in (M5Grade.QUALITATIVE, M5Grade.UNAVAILABLE), source


def test_grade_order_is_worst_first():
    assert M5Grade.ORDER[0] == M5Grade.MEASURABLE
    assert worst_grade([M5Grade.MEASURABLE, M5Grade.SCREENING]) == M5Grade.SCREENING
    assert worst_grade([]) == M5Grade.UNAVAILABLE


def test_grade_rejects_an_unmodelled_depth_source():
    g, warnings = grade(
        depth_source=M5DepthSource.METRIC,
        depth_key=None,
        sigma_total_m=0.003,
        deformation_mm=40.0,
        num_pixels=5000,
        fit_ok=True,
        reference_pixels=3000,
    )
    assert g == M5Grade.QUALITATIVE
    assert any("uncertainty model" in w for w in warnings)


def test_every_measurement_carries_a_grade_even_when_unpublished():
    _, m = measure(make_depth(0.0))
    entry = per_damage_entry(m)
    assert entry["grade"] in M5Grade.ORDER
    assert entry["published"] is False
    assert entry["interval_mm"] == [None, None]
    # DepthDamageInfo requires numeric fields; they must not be None.
    assert isinstance(entry["deformation_depth_mm"], float)
    assert isinstance(entry["damage_volume_cm3"], float)
    assert isinstance(entry["affected_area_mm2"], float)


# ─────────────────────────────────────────────────────────────────────────
#  7. Response contract — three consumers, one emitter
# ─────────────────────────────────────────────────────────────────────────
def _sample_response():
    geom = _geometry(make_depth(40.0))
    m = assemble_measurement(
        geom,
        depth_source=M5DepthSource.METRIC,
        depth_key="depthpro",
        panel_area_px=ROI.panel_area_px,
        pixel_to_meter=S_PX,
        depth_map=make_depth(40.0),
        roi_mask=ROI.mask,
    )
    return build_m5_response(
        [m],
        depth_source=M5DepthSource.METRIC,
        depth_method="depthpro",
        active_methods=["metric_depth", "surface_geometry", "metric_volume"],
        damages=[{"damage_type": "dent", "part": "front_left_door"}],
        damages_used=1,
        inference_time_ms=12.5,
    )


def test_response_contains_every_renderer_key():
    resp = _sample_response()
    assert missing_keys(resp, RENDERER_KEYS) == [], missing_keys(resp, RENDERER_KEYS)


def test_response_contains_every_pipeline_schema_key():
    resp = _sample_response()
    assert missing_keys(resp, SCHEMA_KEYS) == [], missing_keys(resp, SCHEMA_KEYS)


def test_response_declares_its_method_and_source():
    resp = _sample_response()
    assert resp["method"] == "depthpro"
    assert resp["depth_source"] == M5DepthSource.METRIC
    assert resp["status"] == "success"
    assert resp["module_id"] == "M5"
    # A magnitude is never emitted without its grade and its interval.
    assert resp["measurement_grade"] in M5Grade.ORDER
    assert len(resp["max_deformation_interval_mm"]) == 2


def test_response_of_a_fallback_never_claims_the_primary_engine():
    resp = build_m5_response(
        [],
        depth_source=M5DepthSource.HEURISTIC,
        depth_method="perspective_heuristic",
        active_methods=[],
        status="success",
        warnings=["no damage regions supplied"],
    )
    assert resp["method"] == "perspective_heuristic"
    assert resp["method"] != "depthpro"
    assert resp["num_damages_measured"] == 0
    assert resp["max_deformation_depth_mm"] == 0.0
    assert "no damage regions supplied" in resp["measurement_warnings"]


def test_failing_depth_source_degrades_the_status():
    resp = build_m5_response(
        [], depth_source=M5DepthSource.UNAVAILABLE, depth_method="none", active_methods=[]
    )
    assert resp["status"] == "degraded"


def test_overall_grade_is_the_weakest_link():
    """M5 must not headline its best region and hide the rest."""
    good = Measurement(
        index=0, damage_type="dent", part_name="door", num_pixels=5000,
        num_reference_pixels=5000, grade=M5Grade.MEASURABLE, measured=True,
        deformation_depth_mm=40.0, damage_volume_cm3=10.0,
        interval_mm=(30.0, 50.0),
    )
    weak = Measurement(
        index=1, damage_type="dent", part_name="door", num_pixels=5000,
        num_reference_pixels=5000, grade=M5Grade.QUALITATIVE, measured=False,
    )
    resp = build_m5_response(
        [good, weak],
        depth_source=M5DepthSource.METRIC,
        depth_method="depthpro",
        active_methods=[],
    )
    assert resp["measurement_grade"] == M5Grade.QUALITATIVE
    assert resp["num_damages_measured"] == 1
    # The reported maximum is that of the region actually published.
    assert resp["max_deformation_depth_mm"] == 40.0


# ─────────────────────────────────────────────────────────────────────────
#  8. Frontend must show what M5 decided, not a hardcoded zero
# ─────────────────────────────────────────────────────────────────────────
def test_module_renderer_reads_the_published_flag(repo_root):
    src = (repo_root / "frontend/src/components/M5DepthRenderer.tsx").read_text("utf-8")
    for key in (
        "measurement_grade",
        "max_deformation_interval_mm",
        "num_damages_measured",
        "scale_source",
        "focal_length_px",
        "published",
    ):
        assert key in src, f"M5DepthRenderer.tsx no longer reads {key}"


def test_pipeline_card_shows_grade_and_interval_and_hides_unpublished(repo_root):
    """The M5 block was extracted from PipelineTestMode into
    M5PipelineSection, so the contract is checked over both files: the card
    still declares what it consumes, and the renderer still gates every
    magnitude on M5's own published flag."""
    card = (repo_root / "frontend/src/components/PipelineTestMode.tsx").read_text("utf-8")
    renderer = (repo_root / "frontend/src/components/M5PipelineSection.tsx").read_text("utf-8")
    src = card + renderer
    for key in ("measurement_grade", "max_deformation_interval_mm", "depth_source"):
        assert key in src, f"{key} no longer read by the M5 pipeline card"
    # The per-damage row must render an em dash unless M5 published a value.
    assert "published ?" in renderer, "magnitude is no longer gated on the published flag"
    assert "'—'" in renderer, "an unpublished magnitude must render an em dash"
    assert "no 95% interval published" in renderer, \
        "a missing interval must be stated, not silently implied"
    assert "3D Damage Measurement" in src


# ─────────────────────────────────────────────────────────────────────────
#  9. ROI construction must use M4's contour, not the bounding box
# ─────────────────────────────────────────────────────────────────────────
def test_m4_four_point_polygon_is_used_instead_of_the_bounding_box():
    """M4 emits nested [[x, y], ...] straight from approxPolyDP, which happily
    simplifies a smooth damage contour to four points. The old ``len >= 6`` gate
    rejected that and fell back to the bounding box, which covers 19-35 % of the
    frame - so the band offered as "undamaged panel" wrapped a window edge or the
    ground, spanned 0.5-0.9 m of depth and tripped MAX_REFERENCE_SPREAD_M,
    withholding every magnitude. Four points is a valid polygon (polygon_mask
    only needs three), so the contour must win.
    """
    quad = {
        "damage_type": "dent",
        "part": "front_left_door",
        "part_name": "front_left_door",
        "bounding_box": [140.0, 140.0, 260.0, 260.0],   # 120x120 = 14,400 px
        "polygon": [[160.0, 160.0], [240.0, 160.0], [240.0, 240.0], [160.0, 240.0]],
    }
    roi = build_damage_roi((H, W), quad, part_mask=None, vehicle_bbox=None, index=0)

    assert roi.used_polygon is True, "a 4-point M4 contour was rejected"
    assert int(roi.mask.sum()) > 0
    # It must be the 80x80 contour, not the 120x120 box.
    assert int(roi.mask.sum()) < 120 * 120


def test_polygon_that_rasterises_empty_falls_back_to_the_bounding_box():
    """Loosening the threshold must never be able to *lose* a damage.

    A flat, odd-length point list passes ``len >= 3`` but polygon_mask() returns
    an all-zero raster; without the fallback the ROI would be empty and the
    damage silently dropped - strictly worse than the old behaviour.
    """
    degenerate = {
        "damage_type": "dent",
        "part": "front_left_door",
        "part_name": "front_left_door",
        "bounding_box": [140.0, 140.0, 260.0, 260.0],
        "polygon": [100.0, 100.0, 100.0],               # odd count -> empty raster
    }
    roi = build_damage_roi((H, W), degenerate, part_mask=None, vehicle_bbox=None, index=0)

    assert roi.used_polygon is False
    assert int(roi.mask.sum()) > 0, "damage was dropped instead of falling back"
    assert any("rasterised empty" in w for w in roi.warnings), roi.warnings


def test_part_mask_uses_the_contour_so_the_reference_ring_stays_on_the_panel():
    """build_part_mask's result is what constrains the reference ring
    (roi.py: ``ring &= part_mask``). A bbox here lets the ring spill onto
    background, which is what trips the spread gate. A four-point contour must
    therefore be preferred over the box.
    """
    from app.services.roi import build_part_mask

    parts = [{
        "name": "front_left_door",
        "polygon": [[100.0, 100.0], [300.0, 100.0], [300.0, 300.0], [100.0, 300.0]],
        "bounding_box": [0.0, 0.0, 400.0, 400.0],        # full frame
    }]
    mask = build_part_mask((H, W), parts, "front_left_door")
    assert mask is not None
    # fillPoly includes both endpoints, so 100..300 is 201 px on a side.
    assert int(mask.sum()) == 201 * 201, "part mask used the bounding box, not the contour"
    assert int(mask.sum()) < 400 * 400, "full-frame bbox would be 160,000 px"
