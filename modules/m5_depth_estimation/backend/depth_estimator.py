"""
M5 — 3D Depth Estimation Service (Production-Grade Metric Depth).

Uses state-of-the-art metric depth estimation:
  • ZoeDepth or Depth Anything V2 Metric for accurate depth
  • Vehicle-based scale calibration for metric accuracy
  • Proper geometric volume calculation

Provides true metric measurements (mm, cm³) instead of relative scores.
"""
import cv2
import numpy as np
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Any

from app.services.m5_config import M5_OUTPUT_DIR

logger = logging.getLogger(__name__)


class DepthEstimator:
    """
    M5 — Production-grade metric depth estimation.
    
    Uses proper metric depth models and geometric algorithms to provide
    accurate damage measurements in real-world units.
    """

    MODULE_ID = "M5"
    MODULE_NAME = "3D Depth Estimation"
    VERSION = "2.0.0"  # Upgraded to metric depth

    def __init__(self):
        self._metric_depth = None
        self._volume_calc = None
        self._scale_estimator = None
        self._active_methods: List[str] = []
        self._fallback_mode = False

        self._init_metric_depth()
        self._init_volume_calculator()

        if not self._active_methods:
            self._active_methods.append("fallback")
            self._fallback_mode = True

        logger.info(
            f"[M5] DepthEstimator initialized — "
            f"methods: {', '.join(self._active_methods)}, "
            f"fallback: {self._fallback_mode}"
        )

    def _init_metric_depth(self):
        """Load metric depth estimation model."""
        try:
            from app.services.metric_depth_estimator import MetricDepthEstimator
            
            # Try ZoeDepth first, fallback to Depth Anything V2 Metric
            self._metric_depth = MetricDepthEstimator(model_type="zoedepth")
            
            if self._metric_depth.is_available():
                self._active_methods.append("metric_depth")
                logger.info("[M5] Metric depth estimation ready")
            else:
                logger.warning("[M5] Metric depth model not available")
                self._metric_depth = None
                
        except Exception as e:
            logger.warning(f"[M5] Metric depth init failed: {e}")
            logger.info("[M5] Install with: pip install timm torch torchvision")
            self._metric_depth = None

    def _init_volume_calculator(self):
        """Load metric volume calculator."""
        try:
            from app.services.metric_volume_engine import MetricVolumeCalculator
            from app.services.metric_depth_estimator import VehicleScaleEstimator
            
            self._volume_calc = MetricVolumeCalculator()
            self._scale_estimator = VehicleScaleEstimator()
            self._active_methods.append("metric_volume")
            
        except Exception as e:
            logger.warning(f"[M5] Volume calculator init failed: {e}")
            self._volume_calc = None

    def estimate(
        self,
        image: np.ndarray,
        damages: List[Dict[str, Any]],
        vehicle_info: Optional[Dict[str, Any]] = None,
        all_images: Optional[List[np.ndarray]] = None,
        all_image_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run M5 metric depth estimation.

        Args:
            image: Primary BGR image
            damages: Damage list from M4
            vehicle_info: Vehicle detection info from M2 (for scale calibration)
            all_images: Optional list of multiple images
            all_image_paths: Optional file paths

        Returns:
            M5 output dict with metric measurements
        """
        start = time.time()
        session_id = str(uuid.uuid4())[:8]

        # Use metric depth if available, otherwise fallback
        if self._metric_depth is not None and not self._fallback_mode:
            result = self._run_metric_depth(image, damages, vehicle_info, session_id)
        else:
            result = self._run_fallback(image, damages, session_id)

        result["module_id"] = self.MODULE_ID
        result["module_version"] = self.VERSION
        result["active_methods"] = self._active_methods
        result["inference_time_ms"] = round((time.time() - start) * 1000)

        logger.info(
            f"[M5] Complete — method={result.get('method')}, "
            f"damages_measured={result.get('num_damages_measured', 0)}, "
            f"max_depth={result.get('max_deformation_depth_mm', 0):.1f}mm, "
            f"time={result['inference_time_ms']}ms"
        )

        return result

    def _run_metric_depth(
        self,
        image: np.ndarray,
        damages: List[Dict[str, Any]],
        vehicle_info: Optional[Dict[str, Any]],
        session_id: str,
    ) -> Dict[str, Any]:
        """
        Production metric depth path with proper measurements.
        """
        result: Dict[str, Any] = {
            "status": "success",
            "method": "metric_depth",
            "depth_map_path": None,
            "depth_colorized_path": None,
            "point_cloud_path": None,
            "per_damage": [],
            "total_volume_cm3": 0.0,
            "max_deformation_depth_mm": 0.0,
            "num_damages_measured": 0,
            "damages_used": len(damages),
            "damages": damages,  # Pass through for M6
        }

        if not damages:
            logger.info("[M5] No damages to measure")
            return result

        try:
            # Step 1: Get vehicle bbox for scale calibration
            vehicle_bbox = None
            vehicle_type = "car"
            if vehicle_info:
                vehicle_bbox = vehicle_info.get("bounding_box")
                vehicle_type = vehicle_info.get("vehicle_type", "car").lower()

            # Step 2: Estimate metric depth
            depth_result = self._metric_depth.estimate_metric_depth(
                image,
                vehicle_bbox=vehicle_bbox
            )
            
            depth_metric = depth_result["depth_metric"]
            result["depth_method"] = depth_result["method"]
            result["scale_factor"] = depth_result.get("scale_factor", 1.0)
            
            # Save depth visualization
            depth_vis_path = self._save_depth_vis(depth_result["depth_vis"], session_id)
            result["depth_map_path"] = depth_vis_path
            result["depth_colorized_path"] = depth_vis_path

            # Step 3: Calculate pixel-to-meter ratio
            if vehicle_bbox:
                h, w = image.shape[:2]
                # Get median depth at vehicle
                vx1, vy1, vx2, vy2 = [int(v) for v in vehicle_bbox]
                vx1, vy1 = max(0, vx1), max(0, vy1)
                vx2, vy2 = min(w, vx2), min(h, vy2)
                vehicle_depth = np.median(depth_metric[vy1:vy2, vx1:vx2])
                
                pixel_to_meter = self._scale_estimator.estimate_pixel_to_meter_ratio(
                    vehicle_bbox,
                    vehicle_type,
                    w,
                    float(vehicle_depth)
                )
            else:
                # Fallback: assume typical scale
                pixel_to_meter = 0.001  # 1 pixel ≈ 1mm (rough estimate)
                logger.warning("[M5] No vehicle bbox - using fallback scale")

            # Step 4: Calculate metrics for each damage
            if self._volume_calc:
                for i, dmg in enumerate(damages):
                    bbox = dmg.get("bounding_box", [])
                    if len(bbox) < 4:
                        continue

                    polygon = dmg.get("polygon")
                    if polygon and len(polygon) > 0:
                        mask = self._create_polygon_mask(image.shape[:2], polygon)
                    else:
                        mask = self._create_bbox_mask(image.shape[:2], bbox)

                    # Calculate metrics
                    metrics = self._volume_calc.calculate_damage_metrics(
                        depth_metric,
                        bbox,
                        mask,
                        pixel_to_meter
                    )

                    result["per_damage"].append({
                        "damage_index": i,
                        "damage_type": dmg.get("damage_type", "unknown"),
                        "part": dmg.get("part", "unknown"),
                        **metrics
                    })

                    result["total_volume_cm3"] += metrics["damage_volume_cm3"]
                    result["max_deformation_depth_mm"] = max(
                        result["max_deformation_depth_mm"],
                        metrics["deformation_depth_mm"]
                    )

                result["num_damages_measured"] = len([
                    d for d in result["per_damage"]
                    if d.get("damage_volume_cm3", 0) > 0
                ])

        except Exception as e:
            logger.error(f"[M5] Metric depth processing failed: {e}")
            import traceback
            traceback.print_exc()
            result["status"] = "error"
            result["error"] = str(e)

        return result

    def _run_fallback(
        self,
        image: np.ndarray,
        damages: List[Dict[str, Any]],
        session_id: str,
    ) -> Dict[str, Any]:
        """
        Fallback mode when metric depth is not available.
        Returns relative measurements with clear warnings.
        """
        logger.warning("[M5] Running in fallback mode - measurements are relative only")
        
        return {
            "status": "fallback",
            "method": "relative_only",
            "per_damage": [],
            "total_volume_cm3": 0.0,
            "max_deformation_depth_mm": 0.0,
            "num_damages_measured": 0,
            "damages_used": len(damages),
            "damages": damages,
            "warning": "Metric depth model not available - install ZoeDepth or Depth Anything V2 Metric",
        }

    def _create_bbox_mask(self, image_shape: tuple, bbox: List[float]) -> np.ndarray:
        """Create a binary mask from bounding box."""
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        mask[y1:y2, x1:x2] = 1
        
        return mask

    def _create_polygon_mask(self, shape: tuple, polygon: list) -> np.ndarray:
        """Create binary mask from polygon points."""
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        try:
            pts = np.array(polygon, dtype=np.int32)
            if pts.ndim == 3:
                pts = pts.reshape(-1, 2)
            cv2.fillPoly(mask, [pts], (1,))
        except Exception:
            pass
        return mask

    def _save_depth_vis(self, depth_vis: np.ndarray, session_id: str) -> str:
        """Save depth visualization."""
        from app.services.m5_config import DEPTHMAP_DIR
        
        DEPTHMAP_DIR.mkdir(parents=True, exist_ok=True)
        vis_path = DEPTHMAP_DIR / f"{session_id}_depth_vis.png"
        cv2.imwrite(str(vis_path), depth_vis)
        
        return str(vis_path)

    def is_available(self) -> bool:
        """Whether metric depth estimation is available."""
        return self._metric_depth is not None and self._metric_depth.is_available()

    def get_info(self) -> Dict[str, Any]:
        """Module metadata."""
        return {
            "module_id": self.MODULE_ID,
            "module_name": self.MODULE_NAME,
            "version": self.VERSION,
            "active_methods": self._active_methods,
            "metric_depth_ready": self.is_available(),
            "volume_calculator_ready": self._volume_calc is not None,
            "fallback_mode": self._fallback_mode,
        }
