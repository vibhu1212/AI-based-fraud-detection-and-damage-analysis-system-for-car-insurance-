"""
Production-Grade Metric Depth Estimation for M5

Uses state-of-the-art models for accurate metric depth:
1. Apple DepthPro - Best accuracy (Risk=0.026, EdgeSharpness=7.1)
2. Depth Anything V2 Metric - Fast fallback (1483ms latency)
3. Scale recovery using known vehicle dimensions

This replaces the relative depth approach with true metric measurements.
"""
import os
import cv2
import numpy as np
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from .m5_config import DEPTHPRO_MODEL_ID, DEPTHPRO_MODEL_REVISION, M5ScaleConfig

logger = logging.getLogger(__name__)


_depth_estimator_instance = None

class MetricDepthEstimator:
    """
    Metric depth estimation using Apple DepthPro.

    Provides absolute depth measurements in meters, which can be converted to
    millimeters for damage depth quantification.
    """

    def __new__(cls, model_type: str = "zoedepth"):
        global _depth_estimator_instance
        if _depth_estimator_instance is None:
            _depth_estimator_instance = super().__new__(cls)
            _depth_estimator_instance._initialized = False
        return _depth_estimator_instance

    def __init__(self, model_type: str = "zoedepth"):
        if self._initialized:
            return
        self._initialized = True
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

            if self.model_type == "depthpro":
                self._load_depthpro()
            elif self.model_type == "depth_anything_v2_metric":
                self._load_depth_anything_metric()
            else:
                self._load_depthpro()

            self._ready = True
            logger.info(f"Metric depth model loaded: {self.model_type} on {self.device}")

        except Exception as e:
            logger.error(f"Failed to load metric depth model: {e}")
            logger.info("Install with: pip install timm torch torchvision transformers")

    def _load_depthpro(self):
        """Load Apple DepthPro for metric depth estimation.

        Loaded **from the local HF cache first**. Startup used to issue a
        string of HEAD requests to huggingface.co before the weights appeared
        (measured on the startup trace), which made cold start depend on the
        network and blew the W09 startup budget. The weights are already on
        disk, so the network is only consulted if the cache is incomplete.

        The HF ``depth-estimation`` pipeline is deliberately *not* used for
        inference: its ``postprocess`` discards the model's predicted focal
        length and min-max normalises the depth to a 0-255 image. Bypassing it
        keeps the exact same preprocess -> forward -> postprocess calls (so
        results stay bit-comparable with the saved benchmark JSONs) while
        recovering ``focal_length``, which is what makes ``s_px = Z / f``
        principled instead of a guess.
        """
        try:
            from transformers import pipeline as hf_pipeline

            logger.info("Loading Apple DepthPro...")

            kwargs = dict(
                task="depth-estimation",
                model=DEPTHPRO_MODEL_ID,
                revision=DEPTHPRO_MODEL_REVISION,
                device=0 if self.device == "cuda" else -1,
            )
            try:
                self.pipe = hf_pipeline(local_files_only=True, **kwargs)
                logger.info("✓ Apple DepthPro loaded from local cache (offline)")
            except Exception as offline_err:
                logger.info(
                    "Local-cache load failed (%s); retrying with network enabled",
                    offline_err,
                )
                self.pipe = hf_pipeline(**kwargs)
                logger.info("✓ Apple DepthPro loaded (network)")

            self.model_type = "depthpro"
            self.image_processor = getattr(self.pipe, "image_processor", None)
            self.focal_length_px: Optional[float] = None

            logger.info("✓ Apple DepthPro ready on %s", self.device)

        except Exception as e:
            logger.warning(f"Failed to load Apple DepthPro: {e}")
            logger.info("Trying fallback: Depth Anything V2 Metric")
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

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        start = time.time()
        orig_device = self.device
        fallback_reason = None
        original_height, original_width = image.shape[:2]
        # DepthPro's activation memory grows quickly with source resolution.
        # A bounded 1024 px long edge keeps inference viable on 6 GB cards,
        # while metric depth and focal length are scaled back to source pixels.
        max_inference_edge = 1024
        inference_image = image
        inference_height, inference_width = original_height, original_width
        longest_edge = max(original_height, original_width)
        if longest_edge > max_inference_edge:
            resize_scale = max_inference_edge / longest_edge
            inference_width = max(1, round(original_width * resize_scale))
            inference_height = max(1, round(original_height * resize_scale))
            inference_image = cv2.resize(
                image, (inference_width, inference_height), interpolation=cv2.INTER_AREA
            )
        # Reset so a failed run can never report the previous request's
        # focal length as if it belonged to this one.
        self.focal_length_px = None

        def _run() -> np.ndarray:
            if self.model_type == "depth_anything_v2_metric":
                return self._infer_depth_anything_metric(inference_image)
            return self._infer_depthpro(inference_image)

        try:
            depth_metric = _run()
        except Exception as e:
            fallback_reason = str(e)
            logger.warning(f"[M5] Primary depth inference failed ({e}). Retrying on CPU fallback...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                self.device = "cpu"
                self._move_model_to("cpu")
                depth_metric = _run()
            finally:
                # Previous code set self.device back but never moved the model
                # off CPU, so every later CUDA call would then fail.
                self.device = orig_device
                if orig_device != "cpu":
                    self._move_model_to(orig_device)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if depth_metric.shape != (original_height, original_width):
            depth_metric = cv2.resize(
                depth_metric, (original_width, original_height), interpolation=cv2.INTER_LINEAR
            )
        if self.focal_length_px is not None and inference_width != original_width:
            self.focal_length_px *= original_width / inference_width

        # Scale calibration is OFF by default. It multiplies the whole depth
        # map by a factor derived from an *assumed* focal length (f = width)
        # and a hard-coded car width, applied to a model that already predicts
        # focal length and metric depth. On an absolute-depth model that is a
        # way to make a correct answer wrong, so it is opt-in and reported.
        scale_factor = 1.0
        scale_applied = False
        if vehicle_bbox is not None and M5ScaleConfig.ENABLE_VEHICLE_SCALE_CALIBRATION:
            scale_factor = self._calibrate_scale(
                depth_metric, vehicle_bbox, (image.shape[0], image.shape[1])
            )
            depth_metric = depth_metric * scale_factor
            scale_applied = True

        # Create visualization
        depth_vis = self._visualize_depth(depth_metric)

        elapsed = round((time.time() - start) * 1000)

        return {
            "depth_metric": depth_metric.astype(np.float32),
            "depth_vis": depth_vis,
            "scale_factor": scale_factor,
            "scale_applied": scale_applied,
            "focal_length_px": getattr(self, "focal_length_px", None),
            "method": self.model_type,
            "device": orig_device,
            "fallback_device": "cpu" if fallback_reason is not None and orig_device != "cpu" else None,
            "fallback_reason": fallback_reason,
            "inference_resolution": [inference_height, inference_width],
            "inference_time_ms": elapsed,
        }

    def _move_model_to(self, device: str) -> None:
        """Move whichever model is in play onto ``device``."""
        try:
            if getattr(self, "model", None) is not None:
                self.model.to(device)
            pipe_model = getattr(getattr(self, "pipe", None), "model", None)
            if pipe_model is not None:
                pipe_model.to(device)
        except Exception as e:  # pragma: no cover - device-dependent
            logger.warning(f"[M5] could not move model to {device}: {e}")

    def _infer_depthpro(self, image: np.ndarray) -> np.ndarray:
        """Run Depth Pro inference, keeping the predicted focal length.

        This mirrors ``DepthEstimationPipeline`` exactly — ``preprocess`` →
        ``_forward`` → ``postprocess`` — except that the model's predicted
        ``focal_length`` (a headline Depth Pro capability, enabled by
        ``use_fov_model`` in the shipped config) is captured instead of being
        thrown away. Depth is metric metres: ``predicted_depth`` is the
        reciprocated, fov-scaled disparity, **not** the min-max normalised
        0-255 ``depth`` image the pipeline also returns.
        """
        import torch
        from PIL import Image as PILImage

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        target_size = pil_img.size[::-1]  # (H, W), same as the pipeline

        processor = self.image_processor
        if processor is None or getattr(self, "pipe", None) is None:
            raise RuntimeError("DepthPro processor/model not initialised")

        model = self.pipe.model
        inputs = processor(images=pil_img, return_tensors="pt")
        # The HF pipeline moves inputs to its device; a bare call does not, and
        # passing CPU tensors to a CUDA model fails with a device-mismatch
        # error (and would silently drop to the much slower CPU fallback).
        target_dtype = next(model.parameters()).dtype
        inputs = {
            k: (v.to(self.device, dtype=target_dtype) if torch.is_tensor(v) else v)
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            outputs = model(**inputs)

        results = processor.post_process_depth_estimation(outputs, [target_size])
        first = results[0]

        depth_meters = np.array(first["predicted_depth"].detach().cpu().numpy())

        # Recorded so downstream scale estimation can use s_px = Z / f.
        # NOTE: this is a CUDA tensor. np.array() on one raises, and a bare
        # "except: focal = None" silently threw the prediction away — which is
        # why s_px fell back to an assumed focal length.
        focal = first.get("focal_length")
        self.focal_length_px = None
        if focal is not None:
            try:
                if hasattr(focal, "detach"):
                    focal = focal.detach().cpu().numpy()
                value = float(np.asarray(focal, dtype=np.float64).reshape(-1)[0])
                if np.isfinite(value) and value > 1.0:
                    self.focal_length_px = value
                else:
                    logger.warning("[M5] implausible predicted focal length: %s", value)
            except Exception as e:
                logger.warning("[M5] could not read predicted focal length: %s", e)

        if depth_meters.shape != image.shape[:2]:
            depth_meters = cv2.resize(
                depth_meters, (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        return depth_meters.astype(np.float32)

    def _infer_depth_anything_metric(self, image: np.ndarray) -> np.ndarray:
        """Run Depth Anything V2 Metric inference."""
        import torch
        from PIL import Image as PILImage

        if self.model is None or not callable(self.model):
            raise RuntimeError("Depth Anything model is not initialized or callable")

        # Convert BGR to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)

        # Preprocess
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = getattr(outputs, "predicted_depth", None)
            if predicted_depth is None and isinstance(outputs, (tuple, list)):
                predicted_depth = outputs[0]
            if predicted_depth is None:
                raise RuntimeError("Model outputs do not contain predicted_depth")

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
        image_shape: Tuple[int, ...]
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
        h, w = image_shape[:2]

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
        scale_factor = float(np.clip(scale_factor, 0.5, 2.0))

        logger.info(f"Scale calibration: median_depth={median_depth:.2f}m, "
                   f"expected={expected_depth:.2f}m, scale={scale_factor:.3f}")

        return scale_factor

    def _visualize_depth(self, depth_metric: np.ndarray) -> np.ndarray:
        """Create colorized visualization of metric depth with high-contrast percentile normalization."""
        finite = depth_metric[np.isfinite(depth_metric)]
        if finite.size > 100:
            lo = float(np.percentile(finite, 2))
            hi = float(np.percentile(finite, 88))
        else:
            lo, hi = 0.0, 10.0
        if (hi - lo) < 1e-4:
            hi = lo + 1.0

        depth_norm = np.clip((depth_metric - lo) / (hi - lo), 0, 1)
        colored = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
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
        focal_length_px = float(image_width)

        # Real width / depth = pixel width / focal length
        # pixel_to_meter = real_width / pixel_width
        pixel_to_meter = vehicle_width_m / vehicle_width_px

        logger.info(f"Scale estimation: vehicle_width={vehicle_width_px:.0f}px = "
                   f"{vehicle_width_m}m, ratio={pixel_to_meter:.4f} m/px")

        return pixel_to_meter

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

        return area_m2
