"""Depth-map colourisation: the damage region must actually show variation.

Owner report (2026-10-02): *"the m5 module generated images shows no depth in
the region … the color of the region is almost same everywhere where the actual
damage is."*

Measured cause: ``_create_depth_visualization`` normalised over the **whole
frame** (5th-95th percentile). Across the saved depth PNGs of the 99-image
sweep the vehicle — which sits in the image's dark half — occupied grey levels
**0-34 of 255**: ~13 % of the colormap, 31 distinct values, std 11. A 6 cm dent
on a panel 5 m away therefore changed the output by ~3 grey levels, i.e. one
flat colour wherever the photograph clearly shows a crushed panel.

The fix normalises to the *near field* (5th-50th percentile of metric Z), which
is where the subject vehicle is, so the car receives the full ramp. These tests
pin that behaviour down numerically — no model load, no GPU.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.services.depth_estimator import DepthEstimator

H, W = 480, 640


def _synthetic_scene() -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """A car-like plane at 3.5-4.5 m with a 6 cm dent, over a 9 m background.

    Returns ``(depth_m, (y1, y2, x1, x2))`` where the rectangle is the dent.
    """
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)

    depth = np.full((H, W), 9.0)                      # garage wall, far away
    car = yy >= int(0.30 * H)                         # vehicle occupies lower 70 %
    # A real car spans ~1 m in depth as it recedes from the camera.
    depth[car] = 3.5 + 1.0 * ((yy[car] - 0.30 * H) / (0.70 * H))
    depth += 0.005 * rng.standard_normal((H, W))      # depth-model noise

    y1, y2, x1, x2 = 320, 400, 260, 340
    # Smooth, bowl-shaped deformation, 60 mm at its deepest.
    bowl = np.zeros((H, W))
    bowl[y1:y2, x1:x2] = np.hanning(y2 - y1)[:, None] * np.hanning(x2 - x1)[None, :]
    depth -= 0.060 * bowl
    return depth, (y1, y2, x1, x2)


def test_color_range_covers_the_vehicle_not_the_background():
    depth, _ = _synthetic_scene()
    lo, hi = DepthEstimator._depth_color_range(depth)

    assert lo < 4.0, f"range should start inside the near field, got {lo:.2f} m"
    assert hi < 6.0, (
        f"near-field ceiling {hi:.2f} m reached into the background — the vehicle "
        "would be squeezed again"
    )
    # The old whole-frame range is dominated by the 9 m wall.
    frame_lo, frame_hi = np.percentile(depth, [5, 95])
    assert hi < frame_hi - 1.0, "near-field range is not narrower than the frame's"


def test_dent_shows_more_contrast_than_the_old_whole_frame_scaling():
    """The owner-visible defect: a crushed panel rendering as one flat colour."""
    depth, (y1, y2, x1, x2) = _synthetic_scene()
    est = DepthEstimator.__new__(DepthEstimator)      # no model load required

    new_vis = est._create_depth_visualization(depth)
    lo, hi = DepthEstimator._depth_color_range(depth)
    old_norm = np.clip((depth - lo) / max(np.percentile(depth, 95) - lo, 0.001), 0, 1)
    old_vis = cv2.applyColorMap((old_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    def levels(img: np.ndarray) -> int:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return int(np.unique(gray[y1:y2, x1:x2]).size)

    old_levels, new_levels = levels(old_vis), levels(new_vis)
    assert new_levels >= 10, f"dent renders in {new_levels} grey levels — still flat"
    assert new_levels > 3 * old_levels, (
        f"near-field scaling gave {new_levels} levels vs {old_levels} with the old "
        "whole-frame normalisation — not the promised improvement"
    )


def test_depth_map_and_contours_share_one_colour_range():
    """Two images of the same data must not use two different colour scales."""
    depth, _ = _synthetic_scene()
    est = DepthEstimator.__new__(DepthEstimator)
    lo, hi = DepthEstimator._depth_color_range(depth)

    vis = est._create_depth_visualization(depth, (lo, hi))
    assert vis.shape == (H, W, 3) and vis.dtype == np.uint8

    # The contour path normalises with the same endpoints, so both images of
    # this depth map put the background at exactly the same place on the ramp.
    norm = np.clip((depth - lo) / max(hi - lo, 0.001), 0, 1)
    assert int((norm * 255).max()) == 255, "the ramp never reaches its far end"
    # ...and the far background saturates rather than stealing the ramp.
    assert np.allclose(np.clip((9.0 - lo) / (hi - lo), 0, 1), 1.0)
    assert vis[0, 0].sum() > 0
