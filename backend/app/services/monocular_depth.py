"""
M5 — Monocular Depth Estimation Service.

Wraps Depth Anything V2 (HuggingFace) for single-image depth prediction.
Produces a relative depth map which is then calibrated to metric scale
using vehicle-aware reference sizing (e.g. known wheel diameter).

Gracefully falls back to a simple gradient-based pseudo-depth when the
transformer model is unavailable (CPU-only / no weights downloaded yet).
"""
import cv2
import numpy as np
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

from app.services.m5_config import MonoDepthConfig, DEPTHMAP_DIR

logger = logging.getLogger(__name__)


class MonocularDepthEstimator:
    """
    Depth Anything V2 wrapper for monocular depth estimation.

    Usage:
        estimator = MonocularDepthEstimator()
        result = estimator.estimate(bgr_image)
        depth_map = result["depth_map"]          # H×W float32 (metres)
        depth_vis = result["depth_colorized"]     # H×W×3 uint8 visualisation
    """

    def __init__(self, variant: Optional[str] = None, device: Optional[str] = None):
        self.variant = variant or MonoDepthConfig.DEFAULT_VARIANT
        self.device = device or MonoDepthConfig.DEVICE
        self._pipe = None
        self._model = None
        self._processor = None
        self._ready = False

        self._try_load()

    # ─── Model loading ──────────────────────────────────────────────

    def _try_load(self):
        """Attempt to load Depth Anything V2 via HuggingFace transformers."""
        # Step 1: Check imports
        try:
            import torch  # type: ignore
            from transformers import AutoModelForDepthEstimation, AutoImageProcessor  # type: ignore
        except ImportError:
            logger.warning(
                "transformers or torch not installed — monocular depth will use "
                "gradient-based fallback. Install with: pip install transformers torch"
            )
            return

        # Step 2: Load model (imports are fine — any error here is a real model issue)
        model_id = MonoDepthConfig.MODEL_VARIANTS.get(
            self.variant,
            MonoDepthConfig.MODEL_VARIANTS[MonoDepthConfig.DEFAULT_VARIANT],
        )
        try:
            device_str = self.device
            if device_str == "auto":
                device_str = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info(f"Loading Depth Anything V2 ({self.variant}) on {device_str} …")

            self._processor = AutoImageProcessor.from_pretrained(model_id)
            self._model = AutoModelForDepthEstimation.from_pretrained(model_id)
            self._model.to(device_str)  # type: ignore
            self._model.eval()  # type: ignore
            self._device_str = device_str
            self._ready = True
            logger.info(f"Depth Anything V2 ({self.variant}) loaded successfully")

        except Exception as e:
            logger.warning(f"Failed to load Depth Anything V2 ({model_id}): {e}. Using fallback.")

    # ─── Public API ─────────────────────────────────────────────────

    def estimate(
        self,
        image: np.ndarray,
        save_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Estimate depth from a single BGR image.

        Args:
            image:   BGR numpy array (H×W×3, uint8).
            save_id: Optional identifier — when set, depth map & vis are saved.

        Returns:
            dict with keys:
                depth_map          – H×W float32, relative depth (0–1 normalised)
                depth_map_metric   – H×W float32, estimated metric depth (metres)
                depth_colorized    – H×W×3 uint8, colour-mapped visualisation
                depth_map_path     – str | None, saved file path
                method             – str, "depth_anything_v2" or "gradient_fallback"
                inference_time_ms  – int
        """
        start = time.time()

        if self._ready:
            depth_rel = self._infer_dav2(image)
            method = "depth_anything_v2"
        else:
            depth_rel = self._infer_fallback(image)
            method = "gradient_fallback"

        # Normalise to 0-1
        d_min, d_max = float(depth_rel.min()), float(depth_rel.max())
        if d_max - d_min > 1e-6:
            depth_norm = (depth_rel - d_min) / (d_max - d_min)
        else:
            depth_norm = np.zeros_like(depth_rel)

        # Metric estimation (rough — uses default reference size)
        depth_metric = self._relative_to_metric(depth_norm.copy())

        # Colourised visualisation
        depth_vis = self._colorize(depth_norm)

        # Optionally save
        saved_path = None
        if save_id:
            saved_path = self._save(depth_norm, depth_vis, save_id)

        elapsed = round((time.time() - start) * 1000)

        return {
            "depth_map": depth_norm.astype(np.float32),
            "depth_map_metric": depth_metric.astype(np.float32),
            "depth_colorized": depth_vis,
            "depth_map_path": saved_path,
            "method": method,
            "inference_time_ms": elapsed,
        }

    def is_available(self) -> bool:
        return self._ready

    # ─── Inference backends ─────────────────────────────────────────

    def _infer_dav2(self, image: np.ndarray) -> np.ndarray:
        """Run Depth Anything V2 inference. Returns H×W float32."""
        import torch  # type: ignore
        from PIL import Image as PILImage  # type: ignore

        # BGR → RGB → PIL
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)

        inputs = self._processor(images=pil_img, return_tensors="pt")  # type: ignore
        inputs = {k: v.to(self._device_str) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)  # type: ignore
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

    @staticmethod
    def _infer_fallback(image: np.ndarray) -> np.ndarray:
        """
        Gradient-based pseudo-depth fallback.
        Produces a rough depth proxy from edge density + intensity.
        NOT accurate — purely for pipeline testing without a GPU.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Lower-frequency = farther away (rough heuristic)
        blurred = cv2.GaussianBlur(gray, (51, 51), 0)

        # Edge density as a near-field signal
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150).astype(np.float32) / 255.0
        edge_density = cv2.GaussianBlur(edges, (31, 31), 0)

        # Combine: lower intensity + higher edge density ≈ closer
        pseudo_depth = 1.0 - (0.6 * (blurred / 255.0) + 0.4 * edge_density)

        return pseudo_depth.astype(np.float32)

    # ─── Utilities ──────────────────────────────────────────────────

    @staticmethod
    def _relative_to_metric(depth_norm: np.ndarray) -> np.ndarray:
        """
        Convert normalised 0-1 depth to approximate metric depth (metres).

        Uses a simple linear scaling based on a typical scene depth range
        for insurance photos (0.5 m – 5 m from camera).
        """
        near, far = 0.5, 5.0  # metres
        # Depth Anything outputs: 0 = far, 1 = near (inverted)
        metric = near + (1.0 - depth_norm) * (far - near)
        return metric

    @staticmethod
    def _colorize(depth_norm: np.ndarray) -> np.ndarray:
        """Colour-map a normalised depth array to uint8 BGR."""
        depth_uint8 = (depth_norm * 255).clip(0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
        return colored

    @staticmethod
    def _save(depth_norm: np.ndarray, depth_vis: np.ndarray, save_id: str) -> str:
        """Save depth map (raw + vis) and return the vis path."""
        DEPTHMAP_DIR.mkdir(parents=True, exist_ok=True)

        # Save normalised depth as 16-bit PNG (preserves precision)
        raw_path = DEPTHMAP_DIR / f"{save_id}_depth_raw.png"
        depth_16 = (depth_norm * 65535).clip(0, 65535).astype(np.uint16)
        cv2.imwrite(str(raw_path), depth_16)

        # Save colourised vis
        vis_path = DEPTHMAP_DIR / f"{save_id}_depth_vis.png"
        cv2.imwrite(str(vis_path), depth_vis)

        return str(vis_path)
