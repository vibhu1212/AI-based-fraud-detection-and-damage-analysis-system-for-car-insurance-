"""
M5 — Region-of-interest construction.

Stage 1 of the M5 v4 pipeline (plan section 7). Given an image shape, one M4
damage region, the M3 part masks and the M2 vehicle box, produce:

  * ``mask``   the damage ROI  = damage polygon  ∩  M3 part mask  ∩  M2 box
  * ``ring``   the reference ring = dilate(mask) \\ mask, still inside the part
               and the vehicle, which is the undamaged panel used to fit Z_ref
  * ``bbox``   the tight bounding box of ``mask``
  * ``panel_area_px``  area of the part panel, used as the denominator for
               "percentage of panel damaged" instead of the whole photograph

Everything is deliberately explicit about *why* a region ended up the way it
did: if an intersection would have emptied the ROI, it is skipped and a
warning is recorded rather than silently producing an empty measurement.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .m5_config import M5MeasurementConfig as Meas

logger = logging.getLogger(__name__)


@dataclass
class DamageROI:
    """One damage region and its undamaged reference ring."""

    index: int
    damage_type: str
    part_name: str
    mask: np.ndarray                    # H x W uint8, 1 inside the ROI
    ring: np.ndarray                    # H x W uint8, 1 on the reference ring
    bbox: Tuple[int, int, int, int]     # x1, y1, x2, y2 (exclusive)
    panel_area_px: int
    used_polygon: bool
    warnings: List[str] = field(default_factory=list)

    @property
    def area_px(self) -> int:
        return int(self.mask.sum())

    @property
    def ring_px(self) -> int:
        return int(self.ring.sum())

    @property
    def is_measurable_geometry(self) -> bool:
        """Enough pixels on both sides of the fit for the measurement to mean anything."""
        return (
            self.area_px >= Meas.MIN_ROI_PIXELS
            and self.ring_px >= Meas.MIN_REFERENCE_PIXELS
        )


def _as_contours(polygon: Any) -> List[np.ndarray]:
    """Normalise any polygon representation into a list of (N, 2) point arrays.

    Three shapes reach this function in practice:

      * M4 damage regions — a flat ``[x1, y1, x2, y2, …]`` or ``[[x, y], …]``
        point list straight out of ``approxPolyDP``;
      * M3 part masks — OpenCV ``findContours`` output nested one level deeper,
        ``[[[x, y], …]]``;
      * the same M3 output with **several contours of different lengths**
        (a part with holes), which numpy refuses to stack at all.

    The old code called ``np.asarray(polygon)`` once and classified the result
    by ``ndim``. That did two pieces of damage: shape ``(1, N, 2)`` — a single
    nested contour, i.e. *every* M3 part — matched neither the ``ndim == 1``
    nor the ``shape[1] == 1`` branch and fell through to ``return mask`` on an
    all-zero raster, so ``build_part_mask`` always took its bounding-box
    fallback and the M5 reference ring was boxed in rather than held on the
    panel; and the ragged multi-contour case raised ``ValueError`` straight out
    of the ROI builder, killing the whole M5 stage (11 of 99 sweep images).
    """
    if polygon is None or len(polygon) == 0:
        return []
    try:
        arr = np.asarray(polygon, dtype=np.float64)
    except (ValueError, TypeError):
        # Ragged: several contours with differing point counts. Recurse one
        # level at a time — numpy will not stack them, cv2 will draw them.
        out: List[np.ndarray] = []
        for item in polygon:
            out.extend(_as_contours(item))
        return out

    if arr.ndim == 1:
        if arr.size % 2 or arr.size < 6:
            return []
        return [arr.reshape(-1, 2)]
    if arr.ndim == 2:
        if arr.shape[1] != 2 or arr.shape[0] < 3:
            return []
        return [arr]
    if arr.ndim == 3 and arr.shape[2] == 2:
        if arr.shape[1] == 1:            # (N, 1, 2): one contour in cv2's shape
            pts = arr.reshape(-1, 2)
            return [pts] if len(pts) >= 3 else []
        # (K, N, 2) or (1, N, 2): K contours, possibly one of them
        return [c for c in (arr[i] for i in range(arr.shape[0])) if len(c) >= 3]
    return []


def polygon_point_count(polygon: Any) -> int:
    """How many coordinate pairs a polygon actually contains (0 if unusable).

    ``len()`` counts the wrong thing for nested M3 contours: a part with two
    contours reports ``len == 2``, so a ``len >= 3`` gate threw away every
    1- and 2-contour part mask. For a flat point list the old ``len()``
    semantics are preserved, odd-length lists included (they still reach
    ``polygon_mask``, which rejects them and triggers the bbox fallback).
    """
    if polygon is None or len(polygon) == 0:
        return 0
    first = polygon[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        return sum(len(c) for c in _as_contours(polygon))
    return len(polygon)


def polygon_mask(shape: Tuple[int, int], polygon: Sequence[float]) -> np.ndarray:
    """Rasterise a flat ``[x1,y1,…]``, a point list ``[[x,y],…]`` or nested
    OpenCV contours ``[[[x,y],…], …]`` (one or many, equal or ragged lengths)."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for pts in _as_contours(polygon):
        p = np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        p[:, 0] = np.clip(p[:, 0], 0, w - 1)
        p[:, 1] = np.clip(p[:, 1], 0, h - 1)
        cv2.fillPoly(mask, [p], 1)
    return mask


def bbox_mask(shape: Tuple[int, int], bbox: Sequence[float]) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if bbox is None or len(bbox) < 4:
        return mask
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return mask


def vehicle_mask(shape: Tuple[int, int], vehicle_bbox: Optional[Sequence[float]]) -> np.ndarray:
    """Full-frame mask unless a vehicle box is known, in which case clip to it."""
    h, w = shape
    if vehicle_bbox is None or len(vehicle_bbox) < 4:
        return np.ones((h, w), dtype=np.uint8)
    return bbox_mask(shape, vehicle_bbox)


def _tight_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def build_damage_roi(
    image_shape: Tuple[int, int],
    damage: Dict[str, Any],
    part_mask: Optional[np.ndarray] = None,
    vehicle_bbox: Optional[Sequence[float]] = None,
    index: int = 0,
) -> DamageROI:
    """Construct the damage ROI and its reference ring.

    Args:
        image_shape: (H, W) of the frame the damage was detected in.
        damage: an M4 damage dict; expects ``bounding_box`` and optionally
            ``polygon``, ``part`` / ``part_name`` and ``damage_type``.
        part_mask: H x W uint8 mask of the M3 part the damage sits on, or None.
        vehicle_bbox: M2 vehicle box, or None.
        index: position of this damage in the M4 list.
    """
    h, w = image_shape
    warnings: List[str] = []

    polygon = damage.get("polygon")
    bbox = damage.get("bounding_box", [])
    # >= 3 *points*, not >= 3 list entries: polygon_point_count() counts
    # coordinate pairs, so a nested contour (len == 1) is not discarded. The
    # old ``len(polygon) >= 6`` gate was stricter than the rasteriser and
    # silently discarded M4's approxPolyDP output back to the bounding box.
    # A bbox covers 19-35% of the frame, so the reference ring then wraps a
    # window edge or the ground and trips MAX_REFERENCE_SPREAD_M - every
    # magnitude withheld. Using M4's own contour is strictly more accurate and
    # leaves the spread gate as the real safety net.
    has_polygon = bool(polygon) and polygon_point_count(polygon) >= 3

    raw = polygon_mask((h, w), polygon) if has_polygon else np.zeros((h, w), np.uint8)

    # A polygon can rasterise to nothing (points collapsed after clipping).
    # Fall back to the bounding box rather than dropping the damage, so the
    # looser >= 3 threshold can never be worse than the old >= 6 one.
    if has_polygon and int(raw.sum()) == 0:
        warnings.append("damage polygon rasterised empty; fell back to the bounding box")
        has_polygon = False
        raw = bbox_mask((h, w), bbox)

    used_polygon = has_polygon

    if raw.sum() == 0:
        warnings.append("empty damage region after rasterisation")
        empty = np.zeros((h, w), dtype=np.uint8)
        return DamageROI(
            index=index,
            damage_type=damage.get("damage_type", "unknown"),
            part_name=_part_name(damage),
            mask=empty,
            ring=empty.copy(),
            bbox=(0, 0, 0, 0),
            panel_area_px=0,
            used_polygon=used_polygon,
            warnings=warnings,
        )

    if not has_polygon:
        warnings.append(
            "no polygon supplied; used the damage bounding box, which may include background"
        )

    # ── intersect with the part mask (M3) ───────────────────────────────────
    panel_area_px = 0
    if part_mask is not None and part_mask.shape == (h, w) and part_mask.any():
        part = (part_mask > 0).astype(np.uint8)
        panel_area_px = int(part.sum())
        inter = raw & part
        if inter.sum() >= max(16, int(0.25 * raw.sum())):
            raw = inter
        else:
            # Intersecting would have destroyed the ROI (the detector and the
            # segmenter disagree). Keep the damage region and say so.
            warnings.append(
                "damage region does not overlap its M3 part mask; part intersection skipped"
            )

    # ── clip to the vehicle (M2) ────────────────────────────────────────────
    veh = vehicle_mask((h, w), vehicle_bbox)
    if vehicle_bbox is not None and len(vehicle_bbox) >= 4:
        inter = raw & veh
        if inter.sum() >= max(16, int(0.25 * raw.sum())):
            raw = inter
        else:
            warnings.append("damage region falls outside the M2 vehicle box; clipping skipped")

    mask = raw.astype(np.uint8)

    # ── reference ring: dilate(mask) \\ mask, still on the same panel ───────
    kernel = np.ones(
        (Meas.REFERENCE_RING_DILATE_PX, Meas.REFERENCE_RING_DILATE_PX), np.uint8
    )
    grown = cv2.dilate(mask, kernel, iterations=Meas.REFERENCE_RING_DILATE_ITERS)
    ring = ((grown > 0) & (mask == 0)).astype(np.uint8)
    if part_mask is not None and part_mask.shape == (h, w) and part_mask.any():
        ring &= (part_mask > 0).astype(np.uint8)
    ring &= veh

    if int(ring.sum()) < Meas.MIN_REFERENCE_PIXELS:
        # Fall back to a band just outside the ROI, then to the panel itself.
        alt = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        alt = ((alt > 0) & (mask == 0)).astype(np.uint8)
        if part_mask is not None and part_mask.shape == (h, w) and part_mask.any():
            alt &= (part_mask > 0).astype(np.uint8)
        alt &= veh
        if int(alt.sum()) >= Meas.MIN_REFERENCE_PIXELS:
            ring = alt
            warnings.append("reference ring narrowed to a 2 px band around the damage")
        else:
            warnings.append(
                "reference ring has fewer than %d pixels; the fit will be untrusted"
                % Meas.MIN_REFERENCE_PIXELS
            )

    if panel_area_px == 0:
        panel_area_px = int((veh > 0).sum()) or (h * w)

    part_name = _part_name(damage)
    if panel_area_px and int(mask.sum()) > panel_area_px:
        warnings.append("damage region is larger than its part panel")

    return DamageROI(
        index=index,
        damage_type=damage.get("damage_type", "unknown"),
        part_name=part_name,
        mask=mask,
        ring=ring,
        bbox=_tight_bbox(mask),
        panel_area_px=int(panel_area_px),
        used_polygon=used_polygon,
        warnings=warnings,
    )


def _part_name(damage: Dict[str, Any]) -> str:
    for key in ("part", "part_name", "part_name_detected"):
        value = damage.get(key)
        if isinstance(value, str) and value:
            return value
    return "vehicle_body"


def build_part_mask(
    image_shape: Tuple[int, int], parts: Optional[List[Dict[str, Any]]], part_name: str
) -> Optional[np.ndarray]:
    """Mask of a single M3 part, matched by name, from bbox-or-polygon entries."""
    if not parts or not part_name:
        return None
    h, w = image_shape
    wanted = part_name.lower()
    combined = np.zeros((h, w), dtype=np.uint8)
    for part in parts:
        name = str(part.get("name", "")).lower()
        if not name or (name != wanted and wanted not in name and name not in wanted):
            continue
        poly = part.get("polygon") or part.get("mask_polygon")
        # >= 3 *points*, counted across contours: M3 nests its output one
        # level deeper than M4 (``[[[x, y], …]]``), and a part with holes has
        # several contours of different lengths. ``len(poly) >= 3`` therefore
        # rejected every 1- and 2-contour part, and this mask is what
        # constrains the reference ring to the panel (roi.py: ``ring &=
        # part_mask``) — without it the ring spills onto background and trips
        # the spread gate. polygon_mask() rasterises all of these now,
        # ragged lengths included.
        contour = polygon_mask((h, w), poly) if poly and polygon_point_count(poly) >= 3 else None
        if contour is not None and int(contour.sum()) > 0:
            combined |= contour
        else:
            bbox = part.get("bounding_box")
            if bbox and len(bbox) >= 4:
                combined |= bbox_mask((h, w), bbox)
    return combined if combined.any() else None
