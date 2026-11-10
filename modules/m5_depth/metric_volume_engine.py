"""
Production-Grade Metric Volume Calculation for Damage Quantification

Uses proper geometric algorithms with metric depth to calculate:
1. Damage depth (mm) - actual deformation depth
2. Damage volume (cm³) - actual volume of deformed material
3. Affected area (mm²) - actual surface area

This replaces the relative scoring approach with true metric measurements.

Two entry points exist:

``measure_damage``     M5 v4.0.0 primary path (plan section 8.2). Fits the
                       undamaged reference surface Z_ref on the *reference
                       ring* returned by :mod:`m5_depth.roi`, measures the
                       deformation inside the ROI, and reports the fit
                       residual so the uncertainty model can use it. Depths
                       are converted m -> mm with a single factor of 1000.

``calculate_damage_metrics``  Original entry point, retained for compatibility.
                       It fits on a dilated band around the bbox rather than
                       the ROI-constrained ring. Prefer ``measure_damage``.

Unit discipline (the bug this module exists to prevent):
    * depth differences are already in metres   ->  x 1000          gives mm
    * pixel_to_meter is metres per pixel        ->  used ONLY when
                                                     integrating area/volume,
                                                     never on a depth term
"""
from __future__ import annotations

import cv2
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from scipy import ndimage
from scipy.spatial import ConvexHull

from .m5_config import M5MeasurementConfig as Meas

logger = logging.getLogger(__name__)


@dataclass
class GeometryMeasurement:
    """Result of fitting a reference surface and measuring one damage ROI."""

    index: int
    damage_type: str
    part_name: str
    num_pixels: int
    num_reference_pixels: int
    # Raw geometry, in real units.
    depth_p95_mm: float = 0.0
    mean_deformation_mm: float = 0.0
    affected_area_mm2: float = 0.0
    damage_volume_cm3: float = 0.0
    # Depth of the undamaged panel at this site (camera -> panel distance).
    reference_depth_m: float = 0.0
    # Uncertainty inputs consumed by the feature/uncertainty stage.
    sigma_fit_m: float = 0.0
    reference_rms_m: float = 0.0
    fit_ok: bool = False
    cross_section_profile: List[Dict[str, float]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def measured(self) -> bool:
        return self.fit_ok and self.depth_p95_mm >= Meas.MIN_DEFORMATION_MM


class MetricVolumeCalculator:
    """
    Calculate damage volume using metric depth maps and proper geometric algorithms.

    Methods:
    1. Surface fitting - fit reference surface to undamaged area
    2. Deformation measurement - measure depth deviation from reference
    3. Volume integration - integrate deformation over affected area
    """

    def __init__(self):
        """Initialize volume calculator."""
        self.min_deformation_mm = 0.5  # Minimum detectable deformation (0.5mm)
        self.max_deformation_mm = 100.0  # Maximum realistic deformation (100mm)

    # ════════════════════════════════════════════════════════════════════
    #  M5 v4 primary path  (plan section 8.2)
    # ════════════════════════════════════════════════════════════════════
    def measure_damage(
        self,
        depth_m: np.ndarray,
        roi,
        pixel_to_meter: float,
        depth_percentile: Optional[float] = None,
    ) -> GeometryMeasurement:
        """Fit Z_ref on the ROI's reference ring and measure one damage site.

        Args:
            depth_m: H x W float array of metric depth in **metres**, at the
                same resolution as the ROI masks (resized if it is not).
            roi: :class:`m5_depth.roi.DamageROI` — supplies ``mask``, ``ring``,
                metadata and, crucially, the *panel-constrained* reference ring
                (unlike :meth:`calculate_damage_metrics`, which fits on an
                unconstrained dilated band).
            pixel_to_meter: image-plane scale, **metres per pixel**. Used only
                for the area and volume integrals. It must never be applied to
                a depth term — depth is already in metres.
            depth_percentile: overrides ``M5MeasurementConfig.DEPTH_PERCENTILE``.

        Returns:
            GeometryMeasurement with everything in mm / mm² / cm³, plus
            ``sigma_fit_m`` and ``reference_rms_m`` for the uncertainty stage.
        """
        out = GeometryMeasurement(
            index=getattr(roi, "index", 0),
            damage_type=getattr(roi, "damage_type", "unknown"),
            part_name=getattr(roi, "part_name", "vehicle_body"),
            num_pixels=roi.area_px,
            num_reference_pixels=roi.ring_px,
            warnings=list(getattr(roi, "warnings", [])),
        )

        depth = np.asarray(depth_m, dtype=np.float64)
        if depth.ndim != 2 or depth.size == 0:
            out.warnings.append("depth map missing or malformed")
            return out

        mask = np.asarray(roi.mask)
        ring = np.asarray(roi.ring)

        # Depth maps are frequently produced at a reduced resolution for the
        # latency budget; bring them back to the mask resolution rather than
        # silently measuring the wrong pixels.
        if depth.shape != mask.shape:
            depth = cv2.resize(
                depth, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR
            )

        if depth.shape != mask.shape or mask.shape != ring.shape:
            out.warnings.append("depth / mask shapes disagree")
            return out

        roi_bool = mask.astype(bool)
        ring_bool = ring.astype(bool)

        if not roi_bool.any():
            out.warnings.append("empty damage ROI")
            return out
        if int(ring_bool.sum()) < Meas.MIN_REFERENCE_PIXELS:
            out.warnings.append(
                "reference ring too small (%d < %d px); fit untrusted"
                % (int(ring_bool.sum()), Meas.MIN_REFERENCE_PIXELS)
            )

        # Replace non-finite values before they poison the least-squares fit.
        if not np.isfinite(depth).all():
            depth = np.where(np.isfinite(depth), depth, 0.0)
            out.warnings.append("depth map contained non-finite values")

        # ── 1. reference surface, fitted on the ring only ─────────────────
        z_ref, ok, rms, sigma_extrap, ring_spread = self._fit_reference_surface_ring(
            depth, ring_bool, roi_bool
        )
        out.fit_ok = ok
        out.reference_rms_m = rms
        out.sigma_fit_m = sigma_extrap

        # ── 1b. is the "reference panel" actually a panel? ───────────────
        # The decisive check on real photographs. If the band used as the
        # undamaged baseline spans most of a metre of depth it is not one
        # panel — it wraps a depth discontinuity (window edge, ground, the far
        # side of the car). A quadratic fits such a band convincingly
        # (low rms) and is then extrapolated into nonsense: this exact case
        # produced a 1111 mm "dent" graded MEASURABLE with a ±27 mm interval.
        # MAD-based trimming cannot help, because the spread is a smooth ramp,
        # not a tail of outliers.
        if ring_spread > Meas.MAX_REFERENCE_SPREAD_M:
            out.fit_ok = False
            out.warnings.append(
                "reference region spans %.0f cm of depth (ceiling %.0f cm) — it is "
                "not a single undamaged panel, so no deformation magnitude can be "
                "derived from it"
                % (ring_spread * 100.0, Meas.MAX_REFERENCE_SPREAD_M * 100.0)
            )
            return out

        if not ok:
            out.warnings.append(
                "reference surface fit did not converge; no measurement taken"
            )
            return out

        # ── 2. deformation inside the ROI  (metres) ───────────────────────
        delta_m = np.abs(z_ref[roi_bool] - depth[roi_bool])

        if delta_m.size == 0:
            out.warnings.append("no pixels measured inside the ROI")
            return out

        # ── 2b. noise floor: integrate what is distinguishable, not what is
        #    merely present. ``delta_m`` is an *absolute* deviation, so it is
        #    strictly positive even on a perfectly flat panel: with 3 mm of
        #    depth-model noise over a 0.05 m² region the old integral reported
        #    ~115 cm³ of metal that was never missing. Pixels below the
        #    reference fit's own residual are therefore not deformation —
        #    they are the model's error — and are excluded from the peak,
        #    the area and the volume alike.
        noise_floor_m = max(rms, Meas.MIN_DEFORMATION_MM / 1000.0)
        significant = delta_m > noise_floor_m

        if not significant.any():
            out.depth_p95_mm = 0.0
            out.mean_deformation_mm = 0.0
            out.warnings.append(
                "no pixel in the damage region deviates from the reference surface "
                "by more than the %.1f mm noise floor; nothing measurable here"
                % (noise_floor_m * 1000.0)
            )
            return out

        measured_m = delta_m[significant]

        pct = depth_percentile or Meas.DEPTH_PERCENTILE
        depth_p95_m = float(np.percentile(measured_m, pct))
        mean_m = float(measured_m.mean())

        # ── 3. metres -> millimetres. One factor of 1000, nothing else. ───
        out.depth_p95_mm = depth_p95_m * 1000.0
        out.mean_deformation_mm = mean_m * 1000.0

        # ── 4. area and volume: here and only here, s_px is applied ───────
        # The area is the deformed footprint, not the M4 detection box.
        s_px = float(pixel_to_meter) if pixel_to_meter and pixel_to_meter > 0 else 1e-3
        out.affected_area_mm2 = float(significant.sum()) * (s_px ** 2) * 1e6
        out.damage_volume_cm3 = float(measured_m.sum()) * (s_px ** 2) * 1e6

        # ── 5. where the undamaged panel sits (for absolute-depth reporting) ──
        if ring_bool.any():
            out.reference_depth_m = float(np.median(depth[ring_bool]))
        elif roi_bool.any():
            out.reference_depth_m = float(np.median(depth[roi_bool]))

        # ── 5b. extract 2D depth cross-section profile curve for visualizer ──
        out.cross_section_profile = self._extract_cross_section_profile(depth, roi_bool, z_ref)

        # ── 6. physical plausibility ──────────────────────────────────────
        # MAX_DEFORMATION_MM is a ceiling, not a hint: a value beyond it means
        # the fit failed, and publishing it would be publishing an artefact.
        if out.depth_p95_mm > Meas.MAX_DEFORMATION_MM:
            out.warnings.append(
                "measured deformation %.0f mm exceeds the %.0f mm plausibility "
                "ceiling — the reference fit is not trustworthy for this region"
                % (out.depth_p95_mm, Meas.MAX_DEFORMATION_MM)
            )
        if out.damage_volume_cm3 > Meas.IMPOSSIBLE_VOLUME_CM3:
            out.warnings.append(
                "measured volume %.0f cm³ exceeds the %.0f cm³ impossible-value "
                "ceiling" % (out.damage_volume_cm3, Meas.IMPOSSIBLE_VOLUME_CM3)
            )
        elif out.damage_volume_cm3 > Meas.MAX_VOLUME_CM3:
            out.warnings.append(
                "measured volume %.1f cm³ is unusually large (reference %.0f cm³) — "
                "confirm against a panel gauge before relying on it"
                % (out.damage_volume_cm3, Meas.MAX_VOLUME_CM3)
            )

        return out

    @staticmethod
    def _extract_cross_section_profile(
        depth: np.ndarray,
        roi_bool: np.ndarray,
        z_ref: np.ndarray,
        num_samples: int = 30,
    ) -> List[Dict[str, float]]:
        """Extract a 2D depth cross-section profile along the major axis of the ROI."""
        ys, xs = np.where(roi_bool)
        if len(ys) < 5:
            return []

        ymin, ymax = int(ys.min()), int(ys.max())
        xmin, xmax = int(xs.min()), int(xs.max())

        if (xmax - xmin) >= (ymax - ymin):
            cy = (ymin + ymax) / 2.0
            x_pts = np.linspace(xmin, xmax, num_samples)
            y_pts = np.full_like(x_pts, cy)
        else:
            cx = (xmin + xmax) / 2.0
            y_pts = np.linspace(ymin, ymax, num_samples)
            x_pts = np.full_like(y_pts, cx)

        profile = []
        for i in range(num_samples):
            x = int(np.clip(round(x_pts[i]), 0, depth.shape[1] - 1))
            y = int(np.clip(round(y_pts[i]), 0, depth.shape[0] - 1))

            d_m = float(depth[y, x])
            r_m = float(z_ref[y, x])
            dent_mm = max(0.0, (r_m - d_m) * 1000.0) if np.isfinite(d_m) and np.isfinite(r_m) else 0.0

            profile.append({
                "pos_pct": round(float(100.0 * i / max(1, num_samples - 1)), 1),
                "depth_mm": round(d_m * 1000.0, 1),
                "ref_depth_mm": round(r_m * 1000.0, 1),
                "dent_depth_mm": round(dent_mm, 2),
            })

        return profile

    @staticmethod
    def _design_matrix(xn: np.ndarray, yn: np.ndarray, order: int) -> np.ndarray:
        """Polynomial basis in normalised coordinates."""
        if order >= 2:
            return np.column_stack([xn ** 2, yn ** 2, xn * yn, xn, yn, np.ones_like(xn)])
        return np.column_stack([xn, yn, np.ones_like(xn)])

    def _fit_reference_surface_ring(
        self,
        depth: np.ndarray,
        ring_bool: np.ndarray,
        roi_bool: np.ndarray,
    ) -> Tuple[np.ndarray, bool, float, float, float]:
        """Least-squares fit of a 2nd-order surface on the reference ring.

        Returns ``(z_ref, converged, rms, sigma_extrap, ring_spread)`` where
        ``z_ref`` is populated **inside the ROI only** (nothing else reads it,
        and building it over the whole frame cost ~90 MB and ~0.5 s per
        damage).

        ``sigma_extrap`` is the standard prediction interval of the fit
        evaluated at the ROI, not the residual on the fit data. For least
        squares this is ``rms · sqrt(1 + x₀ᵀ(AᵀA)⁻¹x₀)``: the leverage term
        grows with distance from the reference band, so a surface that fits
        its training ring to 13 mm does not get to claim 13 mm authority in
        the middle of a region it has never seen. The residual alone
        understated real errors by up to 80×.

        ``ring_spread`` is the p95–p5 depth range of the (trimmed) reference
        band — the "is this actually one panel?" test.

        Coordinates are normalised to [-1, 1] before solving: the normal
        equations with raw pixel indices are badly conditioned (x² terms reach
        ~1e6) and silently lose precision, which is exactly the kind of defect
        that makes a "measurement" quietly wrong.
        """
        h, w = depth.shape
        empty = np.zeros_like(depth)
        no_fit = (empty, False, 0.0, 0.0, 0.0)

        n_ref = int(ring_bool.sum())
        if n_ref < max(Meas.MIN_REFERENCE_PIXELS, 6):
            return no_fit

        ys, xs = np.nonzero(ring_bool)
        z = depth[ys, xs]
        if z.size < 6:
            return no_fit

        # Judged on the RAW band, before trimming: the question is whether the
        # region offered as "undamaged panel" is one panel at all. Trimming
        # first would let a band that wraps a step or a smooth ramp reject its
        # own diseased half and pass the check.
        ring_spread = float(np.percentile(z, 95) - np.percentile(z, 5))

        # ── robust trimming: deformation that has bled into the ring must not
        #    drag the baseline. Median/MAD rather than mean/std, because the
        #    outliers we are removing are precisely the heavy tail.
        kept = np.ones(z.size, dtype=bool)
        for _ in range(Meas.RING_REJECT_ITERATIONS):
            zk = z[kept]
            if zk.size < 6:
                break
            med = np.median(zk)
            mad = np.median(np.abs(zk - med))
            if mad <= 0:
                break
            robust_sigma = 1.4826 * mad
            candidate = np.abs(z - med) <= Meas.RING_REJECT_SIGMA * robust_sigma
            if candidate.sum() < 6 or np.array_equal(candidate, kept):
                kept = candidate
                break
            kept = candidate
        ys, xs, z = ys[kept], xs[kept], z[kept]
        if z.size < 6:
            return no_fit

        # Normalise so the fit is well conditioned regardless of image size.
        scale = max(h, w) / 2.0
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        xn = (xs - cx) / scale
        yn = (ys - cy) / scale

        order = Meas.SURFACE_FIT_DEGREE
        A = self._design_matrix(xn, yn, order)

        try:
            coeffs, *_ = np.linalg.lstsq(A, z, rcond=None)
        except np.linalg.LinAlgError:
            return (empty, False, 0.0, 0.0, ring_spread)

        resid = A @ coeffs - z
        rms = float(np.sqrt(np.mean(resid ** 2))) if resid.size else 0.0

        # Reject a fit that is worse than no fit at all (a wild surface would
        # manufacture deformation out of nothing).
        span = float(np.ptp(z)) if z.size else 0.0
        if span > 0 and rms > span:
            return (empty, False, rms, rms, ring_spread)

        # ── z_ref and the prediction interval, ROI pixels only ───────────
        ry, rx = np.nonzero(roi_bool)
        if ry.size == 0:
            return (empty, False, rms, rms, ring_spread)

        rxn = (rx - cx) / scale
        ryn = (ry - cy) / scale
        A_roi = self._design_matrix(rxn, ryn, order)

        z_ref = empty
        sigma_extrap = rms
        try:
            z_roi = A_roi @ coeffs
            z_ref = empty.copy()
            z_ref[ry, rx] = z_roi

            # var(pred) = sigma^2 * (1 + x0' (X'X)^-1 x0)
            gram_inv = np.linalg.pinv(A.T @ A)
            lev = np.einsum("ij,jk,ik->i", A_roi, gram_inv, A_roi)
            sigma_px = rms * np.sqrt(1.0 + np.maximum(lev, 0.0))
            # The reported uncertainty must cover where we actually measure,
            # not the average — hence the 95th percentile over the ROI.
            sigma_extrap = float(np.percentile(sigma_px, 95))
            sigma_extrap = max(sigma_extrap, rms, 1e-9)
        except np.linalg.LinAlgError:
            return (empty, False, rms, rms, ring_spread)

        return z_ref, True, rms, sigma_extrap, ring_spread

    def calculate_damage_metrics(
        self,
        depth_map_metric: np.ndarray,
        damage_bbox: List[float],
        damage_mask: np.ndarray,
        pixel_to_meter: float
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive damage metrics from metric depth map.

        Args:
            depth_map_metric: H×W float32 depth in meters
            damage_bbox: [x1, y1, x2, y2] damage bounding box
            damage_mask: H×W binary mask of damage region
            pixel_to_meter: Pixel to meter conversion factor

        Returns:
            dict with:
                - deformation_depth_mm: Maximum deformation depth
                - mean_depth_mm: Average deformation depth
                - damage_volume_cm3: Total volume of deformation
                - affected_area_mm2: Surface area of damage
                - confidence: Measurement confidence (0-1)
        """
        x1, y1, x2, y2 = [int(v) for v in damage_bbox]
        h, w = depth_map_metric.shape

        # Clip to image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return self._empty_result()

        # Extract damage region
        depth_crop = depth_map_metric[y1:y2, x1:x2].copy()
        mask_crop = damage_mask[y1:y2, x1:x2].copy() if damage_mask is not None else np.ones_like(depth_crop, dtype=np.uint8)

        # Step 1: Fit reference surface (undamaged surface)
        reference_surface = self._fit_reference_surface(depth_crop, mask_crop)

        # Step 2: Calculate deformation (depth deviation from reference)
        deformation_map = self._calculate_deformation(depth_crop, reference_surface, mask_crop)

        # Step 3: Convert to millimeters
        deformation_mm = deformation_map * 1000.0  # meters to mm

        # Step 4: Filter noise (< 0.5mm)
        significant_deformation = deformation_mm > self.min_deformation_mm

        if not np.any(significant_deformation):
            return self._empty_result()

        # Step 5: Calculate metrics
        max_depth_mm = float(np.max(deformation_mm[significant_deformation]))
        mean_depth_mm = float(np.mean(deformation_mm[significant_deformation]))

        # Step 6: Calculate volume
        volume_cm3 = self._calculate_volume(
            deformation_mm,
            significant_deformation,
            pixel_to_meter
        )

        # Step 7: Calculate affected area
        area_mm2 = self._calculate_area(
            significant_deformation,
            pixel_to_meter
        )

        # Step 8: Estimate confidence
        confidence = self._estimate_confidence(
            deformation_mm,
            significant_deformation,
            depth_crop
        )

        # Sanity checks
        max_depth_mm = min(max_depth_mm, self.max_deformation_mm)
        volume_cm3 = min(volume_cm3, 500.0)  # Max 500cm³ for single damage

        return {
            "deformation_depth_mm": round(max_depth_mm, 2),
            "mean_depth_mm": round(mean_depth_mm, 2),
            "damage_volume_cm3": round(volume_cm3, 4),
            "affected_area_mm2": round(area_mm2, 1),
            "confidence": round(confidence, 3),
            "method": "metric_depth",
            "num_pixels": int(np.sum(significant_deformation)),
        }

    def _fit_reference_surface(
        self,
        depth_crop: np.ndarray,
        mask_crop: np.ndarray
    ) -> np.ndarray:
        """
        Fit a smooth reference surface representing the undamaged surface.

        Uses polynomial surface fitting on boundary pixels (undamaged area).

        Args:
            depth_crop: Cropped depth map
            mask_crop: Binary mask of damage region

        Returns:
            reference_surface: H×W array of reference depths
        """
        h, w = depth_crop.shape

        # Create boundary region (dilated mask minus original mask)
        kernel = np.ones((9, 9), np.uint8)
        dilated = cv2.dilate(mask_crop, kernel, iterations=3)
        boundary = (dilated > 0) & (mask_crop == 0)

        # If boundary too small, use edge pixels
        if np.sum(boundary) < 30:
            boundary = np.zeros_like(mask_crop, dtype=bool)
            boundary[0, :] = True
            boundary[-1, :] = True
            boundary[:, 0] = True
            boundary[:, -1] = True

        # Get boundary coordinates and depths
        ys, xs = np.where(boundary)
        zs = depth_crop[ys, xs]

        if len(xs) < 6:
            # Not enough points - use median as flat surface
            return np.full_like(depth_crop, np.median(depth_crop), dtype=np.float32)

        # Fit 2D polynomial surface (degree 2)
        # z = a*x² + b*y² + c*xy + d*x + e*y + f
        try:
            # Normalize coordinates
            x_norm = xs.astype(np.float64) / max(w, 1)
            y_norm = ys.astype(np.float64) / max(h, 1)

            # Design matrix
            A = np.column_stack([
                x_norm**2,
                y_norm**2,
                x_norm * y_norm,
                x_norm,
                y_norm,
                np.ones_like(x_norm)
            ])

            # Least squares fit
            coeffs, residuals, rank, s = np.linalg.lstsq(A, zs, rcond=None)

            # Evaluate on full grid
            yy, xx = np.meshgrid(
                np.arange(h, dtype=np.float64) / max(h, 1),
                np.arange(w, dtype=np.float64) / max(w, 1),
                indexing='ij'
            )

            reference = (
                coeffs[0] * xx**2 +
                coeffs[1] * yy**2 +
                coeffs[2] * xx * yy +
                coeffs[3] * xx +
                coeffs[4] * yy +
                coeffs[5]
            )

            return reference.astype(np.float32)

        except Exception as e:
            logger.warning(f"Surface fitting failed: {e}, using median")
            return np.full_like(depth_crop, np.median(zs), dtype=np.float32)

    def _calculate_deformation(
        self,
        depth_crop: np.ndarray,
        reference_surface: np.ndarray,
        mask_crop: np.ndarray
    ) -> np.ndarray:
        """
        Calculate deformation as deviation from reference surface.

        For dents: actual depth < reference (closer to camera)
        For bulges: actual depth > reference (farther from camera)

        Args:
            depth_crop: Actual depth measurements
            reference_surface: Fitted reference surface
            mask_crop: Damage mask

        Returns:
            deformation_map: Absolute deformation in meters
        """
        # Deformation = reference - actual (positive for dents)
        deformation = reference_surface - depth_crop

        # Only consider deformations within mask
        deformation = np.where(mask_crop > 0, deformation, 0)

        # Take absolute value (we care about magnitude, not direction)
        deformation = np.abs(deformation)

        return deformation.astype(np.float32)

    def _calculate_volume(
        self,
        deformation_mm: np.ndarray,
        significant_mask: np.ndarray,
        pixel_to_meter: float
    ) -> float:
        """
        Calculate volume of deformation using numerical integration.

        Volume = ∫∫ depth(x,y) dA

        Args:
            deformation_mm: Deformation depth in mm
            significant_mask: Boolean mask of significant deformation
            pixel_to_meter: Pixel to meter conversion

        Returns:
            volume_cm3: Volume in cubic centimeters
        """
        # Convert deformation to meters
        deformation_m = deformation_mm / 1000.0

        # Pixel area in square meters
        pixel_area_m2 = pixel_to_meter ** 2

        # Volume = sum of (depth × pixel_area) for all pixels
        volume_m3 = np.sum(deformation_m[significant_mask]) * pixel_area_m2

        # Convert to cm³
        volume_cm3 = volume_m3 * 1e6

        return float(volume_cm3)

    def _calculate_area(
        self,
        significant_mask: np.ndarray,
        pixel_to_meter: float
    ) -> float:
        """
        Calculate affected surface area.

        Args:
            significant_mask: Boolean mask of affected pixels
            pixel_to_meter: Pixel to meter conversion

        Returns:
            area_mm2: Area in square millimeters
        """
        # Count pixels
        num_pixels = np.sum(significant_mask)

        # Convert to square meters
        pixel_area_m2 = pixel_to_meter ** 2
        area_m2 = num_pixels * pixel_area_m2

        # Convert to mm²
        area_mm2 = area_m2 * 1e6

        return float(area_mm2)

    def _estimate_confidence(
        self,
        deformation_mm: np.ndarray,
        significant_mask: np.ndarray,
        depth_crop: np.ndarray
    ) -> float:
        """
        Estimate measurement confidence based on various factors.

        Factors:
        1. Depth consistency (low noise = high confidence)
        2. Deformation magnitude (larger = more confident)
        3. Affected area (larger = more confident)

        Returns:
            confidence: 0.0 to 1.0
        """
        if not np.any(significant_mask):
            return 0.0

        # Factor 1: Depth consistency (inverse of coefficient of variation)
        depth_values = depth_crop[significant_mask]
        if len(depth_values) > 1:
            cv = np.std(depth_values) / (np.mean(depth_values) + 1e-6)
            consistency_score = 1.0 / (1.0 + cv)
        else:
            consistency_score = 0.5

        # Factor 2: Deformation magnitude (normalized to 0-1)
        max_deformation = np.max(deformation_mm[significant_mask])
        magnitude_score = min(max_deformation / 20.0, 1.0)  # 20mm = full confidence

        # Factor 3: Affected area (normalized to 0-1)
        num_pixels = np.sum(significant_mask)
        area_score = min(num_pixels / 1000.0, 1.0)  # 1000 pixels = full confidence

        # Combined confidence
        confidence = (
            consistency_score * 0.4 +
            magnitude_score * 0.4 +
            area_score * 0.2
        )

        return float(np.clip(confidence, 0.0, 1.0))

    def _empty_result(self) -> Dict[str, Any]:
        """Return empty result for invalid/no damage."""
        return {
            "deformation_depth_mm": 0.0,
            "mean_depth_mm": 0.0,
            "damage_volume_cm3": 0.0,
            "affected_area_mm2": 0.0,
            "confidence": 0.0,
            "method": "metric_depth",
            "num_pixels": 0,
        }
