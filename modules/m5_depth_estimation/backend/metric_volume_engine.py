"""
Production-Grade Metric Volume Calculation for Damage Quantification

Uses proper geometric algorithms with metric depth to calculate:
1. Damage depth (mm) - actual deformation depth
2. Damage volume (cm³) - actual volume of deformed material
3. Affected area (mm²) - actual surface area

This replaces the relative scoring approach with true metric measurements.
"""
import cv2
import numpy as np
import logging
from typing import Dict, List, Tuple, Any
from scipy import ndimage
from scipy.spatial import ConvexHull

logger = logging.getLogger(__name__)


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
