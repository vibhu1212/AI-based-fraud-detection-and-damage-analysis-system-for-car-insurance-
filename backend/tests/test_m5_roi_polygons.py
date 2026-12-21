"""Regression tests for M5 ROI polygon handling (roi.py).

These cover the two defects the 99-image sweep exposed on 2026-10-02, both
rooted in ``polygon_mask`` classifying a polygon by ``ndim`` alone:

1. **Silent** — M3 nests part contours one level deeper than M4
   (``[[[x, y], …]]`` → shape ``(1, N, 2)``). That shape matched neither the
   ``ndim == 1`` nor the ``shape[1] == 1`` branch, so ``polygon_mask`` returned
   an all-zero raster, ``build_part_mask`` always took its bounding-box
   fallback, and the M5 reference ring was constrained by a *rectangle* rather
   than the panel. The ring then wrapped depth discontinuities and tripped
   ``MAX_REFERENCE_SPREAD_M`` on 48 of 88 sweep images — every magnitude on
   those images withheld.
2. **Crash** — a part with holes yields several contours of *different*
   lengths, which numpy refuses to stack: ``ValueError: setting an array
   element with a sequence … detected shape was (3,) + inhomogeneous part``,
   raised straight out of the ROI builder. 11 of 99 sweep images lost their
   whole M5 stage to it.
"""
from __future__ import annotations

import numpy as np
import pytest

from app.services.roi import (
    build_damage_roi,
    build_part_mask,
    polygon_mask,
    polygon_point_count,
)
from app.services.depth_estimator import DepthEstimator

H, W = 480, 640

# M3's own output style: contours nested one level deeper than M4's.
NESTED_ONE = [[[100, 100], [300, 100], [300, 300], [100, 300]]]
# Two contours, different point counts — numpy raises on this one.
NESTED_RAGGED = [
    [[50, 50], [150, 50], [150, 150], [50, 150], [50, 50]],
    [[300, 200], [400, 200], [440, 300], [360, 340], [300, 260], [300, 200]],
]
# M4's approxPolyDP output: a flat point list.
M4_FLAT = [[160.0, 160.0], [240.0, 160.0], [240.0, 240.0], [160.0, 240.0]]


def test_nested_single_contour_part_rasterises_instead_of_returning_empty():
    """The (1, N, 2) case that silently produced an all-zero mask."""
    mask = polygon_mask((H, W), NESTED_ONE)
    # fillPoly includes both endpoints, so 100..300 is 201 px on a side.
    assert int(mask.sum()) == 201 * 201, "nested contour rasterised empty"


def test_ragged_multi_contour_polygon_does_not_raise():
    """Different contour lengths must draw, not blow up the M5 stage."""
    try:
        mask = polygon_mask((H, W), NESTED_RAGGED)
    except ValueError as e:                      # the exact production failure
        pytest.fail(f"ragged part polygon raised out of the ROI builder: {e}")
    assert int(mask.sum()) > 0
    # Both contours land: the 101x101 square alone would be ~10,201 px.
    assert int(mask.sum()) > 101 * 101, "only one of the two contours was drawn"


def test_flat_m4_damage_polygon_still_rasterises():
    """M4's format must keep working exactly as before."""
    mask = polygon_mask((H, W), M4_FLAT)
    assert int(mask.sum()) == 81 * 81


def test_flat_odd_length_list_is_rejected_not_raised():
    """Odd-length flat lists are invalid, and must fall through as empty."""
    assert int(polygon_mask((H, W), [100.0, 100.0, 100.0]).sum()) == 0
    assert polygon_point_count([100.0, 100.0, 100.0]) == 3  # old len() semantics


def test_polygon_point_count_sees_through_nesting():
    """``len()`` on a nested contour counts contours, not points — a 2-contour
    part reports 2 and was thrown away by every ``len >= 3`` gate."""
    assert len(NESTED_ONE) == 1                  # what the old gate saw
    assert polygon_point_count(NESTED_ONE) >= 3   # what it should have seen
    assert polygon_point_count(NESTED_RAGGED) == 11
    assert polygon_point_count(None) == 0


def test_build_part_mask_uses_the_contour_not_the_bbox():
    """The reference ring is held on the panel by ``ring &= part_mask``; a
    rectangular part bbox lets it spill onto background and trip the spread
    gate. A nested part contour must therefore win over the box."""
    parts = [{
        "name": "front_left_door",
        "polygon": NESTED_ONE,                    # M3 format
        "bounding_box": [0.0, 0.0, 640.0, 480.0],  # whole frame
    }]
    mask = build_part_mask((H, W), parts, "front_left_door")
    assert mask is not None, "part mask missing — ring would be unconstrained"
    assert int(mask.sum()) == 201 * 201, "used the bounding box, not the contour"
    assert int(mask.sum()) < 640 * 480


def test_two_contour_part_is_not_dropped_by_the_length_gate():
    """``len(poly) >= 3`` rejected every 1- and 2-contour part mask."""
    assert len(NESTED_RAGGED) == 2                # old gate: rejected
    parts = [{
        "name": "rear_bumper",
        "polygon": NESTED_RAGGED,
        "bounding_box": [0.0, 0.0, 640.0, 480.0],
    }]
    mask = build_part_mask((H, W), parts, "rear_bumper")
    assert mask is not None
    assert int(mask.sum()) > 0
    assert int(mask.sum()) < 640 * 480, "fell back to the full-frame bbox"


def test_build_damage_roi_accepts_a_nested_damage_polygon():
    """A damage whose polygon arrives nested must still use its contour."""
    damage = {
        "damage_type": "dent",
        "part": "front_left_door",
        "part_name": "front_left_door",
        "bounding_box": [90.0, 90.0, 310.0, 310.0],
        "polygon": NESTED_ONE,
    }
    roi = build_damage_roi((H, W), damage, part_mask=None, vehicle_bbox=None, index=0)
    assert roi.used_polygon is True, "nested polygon fell back to the bbox"
    assert int(roi.mask.sum()) == 201 * 201


def test_m5_part_correlation_requires_spatial_overlap_and_understands_tire_aliases():
    estimator = object.__new__(DepthEstimator)
    damage = {"raw_damage_class": "tire_flat"}
    unrelated_bumper = {"name": "rear_bumper", "bounding_box": [100, 100, 200, 200]}
    tire = {"name": "rear_left_wheel", "bounding_box": [300, 300, 400, 400]}

    assert estimator._find_matching_part((350, 350), [340, 340, 360, 360], [unrelated_bumper], damage) is None
    assert estimator._find_matching_part((350, 350), [340, 340, 360, 360], [unrelated_bumper, tire], damage) == tire
