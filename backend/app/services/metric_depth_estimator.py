"""
Production-Grade Metric Depth Estimation for M5

Uses state-of-the-art models for accurate metric depth:
1. ZoeDepth (NYU) - Metric depth estimation (indoor/outdoor)
2. Depth Anything V2 Metric - Latest metric depth model
3. Scale recovery using known vehicle dimensions

This replaces the relative depth approach with true metric measurements.
"""
import cv2
import numpy as np
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List

logger = logging.getLogger(__name__)


class MetricDepthEstimator:
    """
    Production-grade metric depth estimation using ZoeDepth or Depth Anything V2 Metric.
    
    Provides absolute depth measurements in meters, which can be converted to
    millimeters for damage depth quantification.
    """
    
    def __init__(self, model_type: str = "zoedepth"):
        """
        Initialize metric depth estimator.
        
        Args:
            model_type: "zoedepth" or "depth_anything_v2_metric"
        """
        self.model_type = model_type
        self.model = None
        self.device = None
        self._ready = False
        
        self._load_model()
    
    def _load_model(self):
        """Load the metric depth estimation model."""
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            if self.model_type == "zoedepth":
                self._load_zoedepth()
            elif self.model_type == "depth_anything_v2_metric":
                self._load_depth_anything_metric()
            else:
                logger.error(f"Unknown model type: {self.model_type}")
                return
            
            self._ready = True
            logger.info(f"Metric depth model loaded: {self.model_type} on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load metric depth model: {e}")
            logger.info("Install with: pip install timm torch torchvision")
    
    def _load_zoedepth(self):
        """Load ZoeDepth model for metric depth estimation."""
        try:
            import torch
            
            # ZoeDepth can be loaded via torch.hub
            logger.info("Loading ZoeDepth (NYU) model...")
            
            # Try to load from torch hub
            self.model = torch.hub.load(
                "isl-org/ZoeDepth",
                "ZoeD_NK",  # ZoeDepth trained on NYU + KITTI
                pretrained=True,
                trust_repo=True
            )
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("✓ ZoeDepth loaded successfully")
            
        except Exception as e:
            logger.warning(f"Failed to load ZoeDepth: {e}")
            logger.info("Trying alternative: Depth Anything V2 Metric")
            self.model_type = "depth_anything_v2_metric"
            self._load_depth_anything_metric()
    
    def _load_depth_anything_metric(self):
        """Load Depth Anything V2 with metric head."""
        try:
            import torch
            from transformers import AutoModelForDepthEstimation, AutoImageProcessor
            
            logger.info("Loading Depth Anything V2 Metric...")
            
            # Depth Anything V2 with metric prediction
            model_id = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
            
            self.processor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("✓ Depth Anything V2 Metric loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load Depth Anything V2 Metric: {e}")
            raise
    
    def estimate_metric_depth(
        self,
        image: np.ndarray,
        vehicle_bbox: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Estimate metric depth from image.
        
        Args:
            image: BGR image (H×W×3)
            vehicle_bbox: Optional [x1, y1, x2, y2] for scale calibration
        
        Returns:
            dict with:
                - depth_metric: H×W float32 array in meters
                - depth_vis: H×W×3 uint8 colorized visualization
                - scale_factor: float, calibration factor applied
                - method: str, model used
        """
        if not self._ready:
            raise RuntimeError("Metric depth model not loaded")
        
        start = time.time()
        
        # Run inference
        if self.model_type == "zoedepth":
            depth_metric = self._infer_zoedepth(image)
        else:
            depth_metric = self._infer_depth_anything_metric(image)
        
        # Apply scale calibration if vehicle bbox provided
        scale_factor = 1.0
        if vehicle_bbox is not None:
            scale_factor = self._calibrate_scale(depth_metric, vehicle_bbox, image.shape)
            depth_metric = depth_metric * scale_factor
        
        # Create visualization
        depth_vis = self._visualize_depth(depth_metric)
        
        elapsed = round((time.time() - start) * 1000)
        
        return {
            "depth_metric": depth_metric.astype(np.float32),
            "depth_vis": depth_vis,
            "scale_factor": scale_factor,
            "method": self.model_type,
            "inference_time_ms": elapsed,
        }
    
    def _infer_zoedepth(self, image: np.ndarray) -> np.ndarray:
        """Run ZoeDepth inference."""
        import torch
        from PIL import Image as PILImage
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        
        with torch.no_grad():
            # ZoeDepth returns metric depth directly
            depth = self.model.infer_pil(pil_img)
        
        # Convert to numpy
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()
        
        # Resize to original image size if needed
        if depth.shape != image.shape[:2]:
            depth = cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        
        return depth.astype(np.float32)
    
    def _infer_depth_anything_metric(self, image: np.ndarray) -> np.ndarray:
        """Run Depth Anything V2 Metric inference."""
        import torch
        from PIL import Image as PILImage
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        
        # Preprocess
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
        
        # Interpolate to original size
        h, w = image.shape[:2]
        depth = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()
        
        return depth.astype(np.float32)
    
    def _calibrate_scale(
        self,
        depth_map: np.ndarray,
        vehicle_bbox: List[float],
        image_shape: Tuple[int, int]
    ) -> float:
        """
        Calibrate depth scale using known vehicle dimensions.
        
        Typical car dimensions:
        - Width: 1.7-2.0m
        - Height: 1.4-1.8m
        - Length: 4.0-5.0m
        
        Args:
            depth_map: Metric depth map (may need scale adjustment)
            vehicle_bbox: [x1, y1, x2, y2] of detected vehicle
            image_shape: (height, width) of image
        
        Returns:
            scale_factor: Multiplicative correction factor
        """
        x1, y1, x2, y2 = vehicle_bbox
        h, w = image_shape
        
        # Get median depth in vehicle region
        x1_int, y1_int = max(0, int(x1)), max(0, int(y1))
        x2_int, y2_int = min(w, int(x2)), min(h, int(y2))
        
        if x2_int <= x1_int or y2_int <= y1_int:
            return 1.0
        
        vehicle_depth_region = depth_map[y1_int:y2_int, x1_int:x2_int]
        median_depth = float(np.median(vehicle_depth_region))
        
        if median_depth < 0.1:  # Too close, likely error
            return 1.0
        
        # Estimate vehicle width in pixels
        vehicle_width_px = x2 - x1
        
        # Typical car width: 1.8m (average)
        # Using pinhole camera model: width_real / depth = width_px / focal_length
        # Assume focal_length ≈ image_width (rough estimate for phone cameras)
        assumed_focal_length = w
        
        # Expected depth based on vehicle width
        typical_car_width_m = 1.8
        expected_depth = (typical_car_width_m * assumed_focal_length) / vehicle_width_px
        
        # Scale factor to correct depth
        scale_factor = expected_depth / median_depth
        
        # Sanity check: scale factor should be reasonable (0.5 - 2.0)
        scale_factor = np.clip(scale_factor, 0.5, 2.0)
        
        logger.info(f"Scale calibration: median_depth={median_depth:.2f}m, "
                   f"expected={expected_depth:.2f}m, scale={scale_factor:.3f}")
        
        return float(scale_factor)
    
    def _visualize_depth(self, depth_metric: np.ndarray) -> np.ndarray:
        """Create colorized visualization of metric depth."""
        # Normalize for visualization (clip far distances)
        depth_vis = np.clip(depth_metric, 0, 10.0)  # Clip at 10m
        depth_norm = (depth_vis / 10.0 * 255).astype(np.uint8)
        
        # Apply colormap
        colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)
        
        return colored
    
    def is_available(self) -> bool:
        """Check if model is loaded and ready."""
        return self._ready


class VehicleScaleEstimator:
    """
    Estimate real-world scale using vehicle detection and known dimensions.
    
    This provides accurate metric measurements by using the vehicle as a
    reference object with known dimensions.
    """
    
    # Typical vehicle dimensions (meters)
    VEHICLE_DIMENSIONS = {
        "car": {"width": 1.8, "height": 1.5, "length": 4.5},
        "suv": {"width": 1.9, "height": 1.7, "length": 4.8},
        "truck": {"width": 2.0, "height": 1.8, "length": 5.5},
        "bus": {"width": 2.5, "height": 3.0, "length": 12.0},
        "motorcycle": {"width": 0.8, "height": 1.2, "length": 2.2},
    }
    
    @staticmethod
    def estimate_pixel_to_meter_ratio(
        vehicle_bbox: List[float],
        vehicle_type: str,
        image_width: int,
        depth_at_vehicle: float
    ) -> float:
        """
        Estimate pixel-to-meter conversion ratio.
        
        Args:
            vehicle_bbox: [x1, y1, x2, y2]
            vehicle_type: "car", "suv", "truck", etc.
            image_width: Width of image in pixels
            depth_at_vehicle: Depth at vehicle location (meters)
        
        Returns:
            pixel_to_meter: Conversion factor (meters per pixel)
        """
        x1, y1, x2, y2 = vehicle_bbox
        vehicle_width_px = x2 - x1
        
        # Get typical vehicle width
        vehicle_dims = VehicleScaleEstimator.VEHICLE_DIMENSIONS.get(
            vehicle_type.lower(),
            VehicleScaleEstimator.VEHICLE_DIMENSIONS["car"]
        )
        vehicle_width_m = vehicle_dims["width"]
        
        # Using pinhole camera model
        # Assume focal length ≈ image width (typical for phone cameras)
        focal_length_px = image_width
        
        # Real width / depth = pixel width / focal length
        # pixel_to_meter = real_width / pixel_width
        pixel_to_meter = vehicle_width_m / vehicle_width_px
        
        logger.info(f"Scale estimation: vehicle_width={vehicle_width_px:.0f}px = "
                   f"{vehicle_width_m}m, ratio={pixel_to_meter:.4f} m/px")
        
        return float(pixel_to_meter)
    
    @staticmethod
    def estimate_damage_area_metric(
        damage_bbox: List[float],
        pixel_to_meter: float
    ) -> float:
        """
        Calculate damage area in square meters.
        
        Args:
            damage_bbox: [x1, y1, x2, y2]
            pixel_to_meter: Conversion factor
        
        Returns:
            area_m2: Area in square meters
        """
        x1, y1, x2, y2 = damage_bbox
        width_px = x2 - x1
        height_px = y2 - y1
        
        width_m = width_px * pixel_to_meter
        height_m = height_px * pixel_to_meter
        
        area_m2 = width_m * height_m
        
        return float(area_m2)
