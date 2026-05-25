import io
import cv2
import numpy as np
from typing import Dict
from PIL import Image, ImageChops, ImageEnhance

class ELAGenerator:
    """
    Generates Error Level Analysis (ELA) maps and calculates heuristic tampering scores.
    Differing compression artifacts (from photo splicing) will glow brightly in the ELA map.
    """
    
    def __init__(self, quality: int = 90, scale: float = 10.0):
        self.quality = quality
        self.scale = scale

    def generate_ela(self, image: np.ndarray) -> np.ndarray:
        """
        Generate an ELA map from an OpenCV image/NumPy array.
        Returns a scaled BGR image representing compression differences.
        """
        # Convert BGR (OpenCV) to RGB (PIL)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)

        # Re-save the image at known quality
        buffer = io.BytesIO()
        pil_img.save(buffer, "JPEG", quality=self.quality)
        buffer.seek(0)
        resaved = Image.open(buffer)

        # Calculate absolute difference
        ela_img = ImageChops.difference(pil_img, resaved)

        # Get extremities to calculate scale if auto-scaling
        extrema = ela_img.getextrema()
        max_diff = max([ex[1] for ex in extrema])
        
        if max_diff == 0:
            enhancement = 1.0
        else:
            scale_factor = 255.0 / max_diff
            enhancement = max(1.0, min(scale_factor * (self.scale / 10.0), 40.0))

        # Use bounded dynamic scaling so ELA output stays comparable across images.
        enhancer = ImageEnhance.Brightness(ela_img)
        ela_img = enhancer.enhance(enhancement)

        # Convert back to BGR for OpenCV
        ela_cv = cv2.cvtColor(np.array(ela_img), cv2.COLOR_RGB2BGR)
        return ela_cv

    def extract_features(self, image: np.ndarray, ela_image: np.ndarray) -> Dict[str, float]:
        """Extract edge-aware ELA features for downstream scoring."""
        gray = cv2.cvtColor(ela_image, cv2.COLOR_BGR2GRAY)
        src_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(src_gray, 80, 160)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1) > 0

        hotspots_threshold = float(np.quantile(gray, 0.99))
        hotspots = gray >= hotspots_threshold
        hotspot_count = int(hotspots.sum())

        smooth_mask = ~edges
        smooth_values = gray[smooth_mask] if np.any(smooth_mask) else gray.reshape(-1)

        return {
            "ela_mean": float(gray.mean()),
            "ela_std": float(gray.std()),
            "ela_max": float(gray.max()),
            "ela_p95": float(np.quantile(gray, 0.95)),
            "ela_p99": float(np.quantile(gray, 0.99)),
            "smooth_region_mean": float(smooth_values.mean()) if smooth_values.size else float(gray.mean()),
            "hotspot_ratio": hotspot_count / float(gray.size),
            "hotspot_non_edge_ratio": float(np.logical_and(hotspots, smooth_mask).mean()),
            "hotspot_edge_overlap": float(np.logical_and(hotspots, edges).sum() / max(hotspot_count, 1)),
        }
