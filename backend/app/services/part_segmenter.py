"""
M3 — Part Segmentation Service
Detects and segments vehicle parts (bumper, door, hood, fender, etc).

Primary: YOLOv8-seg model inference (when weights available)
Fallback: Heuristic region-based segmentation using the full image as a single part
"""
import cv2 # type: ignore
import numpy as np # type: ignore
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)

# Standard car parts for detection
CAR_PARTS = [
    "front_bumper", "rear_bumper", "hood", "trunk",
    "front_left_door", "front_right_door", "rear_left_door", "rear_right_door",
    "front_left_fender", "front_right_fender", "rear_left_fender", "rear_right_fender",
    "windshield", "rear_window", "front_left_headlight", "front_right_headlight",
    "rear_left_taillight", "rear_right_taillight", "roof",
    "left_side_mirror", "right_side_mirror", "grille",
    "front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel",
]

# Part criticality for severity scoring (used by M4)
PART_CRITICALITY = {
    # ── Structural / Safety Critical ──
    "windshield":             "critical",
    "rear_window":            "critical",
    "hood":                   "high",
    "roof":                   "high",
    # ── Doors ──
    "front_left_door":        "high",
    "front_right_door":       "high",
    "rear_left_door":         "high",
    "rear_right_door":        "high",
    # ── Front ──
    "front_bumper":           "medium",
    "grille":                 "low",
    "front_left_fender":      "medium",
    "front_right_fender":     "medium",
    "front_left_headlight":   "medium",
    "front_right_headlight":  "medium",
    # ── Rear (previously missing — caused silent default 'medium' for all) ──
    "rear_bumper":            "high",    # Sensor cluster + structural
    "trunk":                  "high",    # Boot lid + lock mechanism
    "rear_left_fender":       "high",    # Quarter panel (structural)
    "rear_right_fender":      "high",
    "rear_left_taillight":    "medium",
    "rear_right_taillight":   "medium",
    # ── Mirrors ──
    "left_side_mirror":       "low",
    "right_side_mirror":      "low",
    # ── Wheels ──
    "front_left_wheel":       "high",
    "front_right_wheel":      "high",
    "rear_left_wheel":        "high",
    "rear_right_wheel":       "high",
    # ── Generic ──
    "vehicle_body":           "medium",
}

MODELS_DIR = Path(__file__).parent.parent.parent / "models"

# Lazy-loaded singleton
_segmenter_model = None


class PartSegmenter:
    """
    Vehicle part segmentation service.
    Uses YOLOv8-seg when weights are available, otherwise falls back to
    heuristic grid-based part estimation.
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.model_type = "none"

        # Try to load YOLO segmentation model
        if model_path:
            self._try_load_model(Path(model_path))
        else:
            # Priority order for model loading:
            # 1. Latest trained model from runs (best.pt with highest epoch)
            # 2. Production model in models directory
            # 3. Fallback to heuristic
            
            RUNS_DIR = Path(__file__).parent.parent.parent / "runs"
            MODELS_DIR = Path(__file__).parent.parent.parent / "models"
            
            candidates = []
            
            # Priority 1: Find latest trained model from runs
            part_runs = RUNS_DIR / "part_segmentation"
            if part_runs.exists():
                # Get all best.pt files with their modification times
                run_candidates = []
                for run_dir in part_runs.glob("yolo11m_parts_v*"):
                    best_pt = run_dir / "weights" / "best.pt"
                    if best_pt.exists():
                        # Get epoch number from results.csv if available
                        results_csv = run_dir / "results.csv"
                        epoch = 0
                        if results_csv.exists():
                            try:
                                import csv
                                with open(results_csv, 'r') as f:
                                    reader = csv.reader(f)
                                    rows = list(reader)
                                    if len(rows) > 1:  # Has data rows
                                        epoch = len(rows) - 1  # Number of epochs completed
                            except:
                                pass
                        
                        run_candidates.append({
                            'path': best_pt,
                            'epoch': epoch,
                            'mtime': best_pt.stat().st_mtime,
                            'name': run_dir.name
                        })
                
                # Sort by epoch (highest first), then by modification time
                run_candidates.sort(key=lambda x: (x['epoch'], x['mtime']), reverse=True)
                
                if run_candidates:
                    best_candidate = run_candidates[0]
                    logger.info(f"[M3] Found trained model: {best_candidate['name']} "
                               f"(epoch {best_candidate['epoch']})")
                    candidates.append(best_candidate['path'])
            
            # Priority 2: Production models in models directory
            candidates.extend([
                MODELS_DIR / "yolo11m_parts_seg.pt",
                MODELS_DIR / "yolov8m_parts_seg.pt",
                MODELS_DIR / "yolov8n_parts_seg.pt",
                MODELS_DIR / "best_parts.pt",
            ])
            
            # Try loading in priority order
            for candidate in candidates:
                if candidate.exists():
                    self._try_load_model(candidate)
                    if self.model is not None:
                        break

        if self.model is None:
            logger.warning("No part segmentation model found — using heuristic fallback")
            self.model_type = "heuristic"
        else:
            logger.info(f"Part segmenter loaded: {self.model_type}")

    def _try_load_model(self, path: Path) -> None:
        """Attempt to load a YOLO segmentation model."""
        try:
            import torch # type: ignore
            from ultralytics import YOLO # type: ignore

            # Patch torch.load for compatibility
            original_load = torch.load
            def patched_load(*args, **kwargs):
                kwargs['weights_only'] = False
                return original_load(*args, **kwargs)
            torch.load = patched_load

            self.model = YOLO(str(path))
            self.model_type = "yolo_seg"
            logger.info(f"Loaded YOLO segmentation model: {path}")

            torch.load = original_load
        except Exception as e:
            logger.warning(f"Failed to load model {path}: {e}")
            self.model = None

    def segment(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Segment vehicle parts in the image.

        Args:
            image: BGR image (numpy array)

        Returns:
            Dict with keys:
                parts: list of detected parts
                model_used: which model/method was used
                inference_time_ms: processing time
        """
        start = time.time()

        if self.model_type == "yolo_seg" and self.model is not None:
            parts = self._segment_with_yolo(image)
            method = "yolo_seg"
        else:
            parts = self._segment_heuristic(image)
            method = "heuristic"

        elapsed = round((time.time() - start) * 1000)

        return {
            "parts": parts,
            "model_used": method,
            "total_parts_detected": len(parts),
            "inference_time_ms": elapsed,
        }

    def _segment_with_yolo(self, image: np.ndarray) -> List[Dict]:
        """Segment parts using YOLO-seg model."""
        model = self.model
        assert model is not None
        try:
            results = model(image, verbose=False, conf=0.3)

            parts = []
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    for i, box in enumerate(result.boxes):
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])

                        # Get class name
                        if hasattr(model, 'names') and cls_id in model.names:
                            raw_name = model.names[cls_id]
                        else:
                            raw_name = f"part_{cls_id}"

                        # Map raw dataset name to canonical part name
                        name_mapping = {
                            "back_bumper": "rear_bumper",
                            "back_glass": "rear_window",
                            "back_left_door": "rear_left_door",
                            "back_left_light": "rear_left_taillight",
                            "back_right_door": "rear_right_door",
                            "back_right_light": "rear_right_taillight",
                            "front_bumper": "front_bumper",
                            "front_glass": "windshield",
                            "front_left_door": "front_left_door",
                            "front_left_light": "front_left_headlight",
                            "front_right_door": "front_right_door",
                            "front_right_light": "front_right_headlight",
                            "hood": "hood",
                            "left_mirror": "left_side_mirror",
                            "right_mirror": "right_side_mirror",
                            "tailgate": "trunk",
                            "trunk": "trunk",
                            "wheel": "front_left_wheel"
                        }
                        name = name_mapping.get(raw_name, raw_name)

                        parts.append({
                            "name": name,
                            "bounding_box": [x1, y1, x2, y2],
                            "confidence": float(f"{conf:.4f}"),
                            "mask_path": None,
                        })

            return parts
        except Exception as e:
            logger.error(f"YOLO segmentation failed: {e}")
            return self._segment_heuristic(image)

    def _detect_view_direction(self, image: np.ndarray) -> str:
        """
        Heuristically detect if image shows front, rear, or side of vehicle.

        Strategy:
          - Rear view: prominent horizontal bar in the lower-center (license plate
            + bumper edge), typically has brake/tail lights on the sides.
          - Front view: headlights + grille pattern (wider bright spots on sides).
          - Side view: door handles, wheel arches span most of the horizontal.

        Returns one of: 'front', 'rear', 'side'
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape

            # Examine bottom strip (bottom 30% of image) for license plate / bumper
            bottom = gray[int(h * 0.70):, :]

            # High horizontal gradient in bottom strip → bumper edge (front OR rear)
            grad_x = cv2.Sobel(bottom, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(bottom, cv2.CV_64F, 0, 1, ksize=3)
            # Rear bumpers have stronger horizontal (y) gradients than vertical (x)
            horizontal_strength = float(np.mean(np.abs(grad_y)))
            vertical_strength   = float(np.mean(np.abs(grad_x)))

            # Check brightness distribution in upper portion (headlights vs taillights)
            # Taillights are typically RED → high R, low B channel
            top_strip = image[int(h * 0.35):int(h * 0.65), :]
            b_mean = float(np.mean(top_strip[:, :, 0]))
            r_mean = float(np.mean(top_strip[:, :, 2]))

            # Rear-view heuristic: red dominant in mid strip AND strong horizontal gradient
            if r_mean > b_mean * 1.10 and horizontal_strength > vertical_strength * 0.8:
                logger.debug(f"[M3] View detected: REAR (r={r_mean:.1f}, b={b_mean:.1f}, "
                             f"h_grad={horizontal_strength:.1f}, v_grad={vertical_strength:.1f})")
                return "rear"

            # Side-view heuristic: very wide aspect ratio or door-like edges spanning image
            if w > h * 1.8:
                logger.debug("[M3] View detected: SIDE (wide aspect ratio)")
                return "side"

            logger.debug("[M3] View detected: FRONT (default)")
            return "front"
        except Exception:
            return "front"

    def _segment_heuristic(self, image: np.ndarray) -> List[Dict]:
        """
        Enhanced heuristic part detection with view-aware zones.

        Automatically detects whether the photo shows the front, rear, or side
        of the vehicle and selects the appropriate spatial zone template.
        This prevents rear-damage claims from being mis-assigned to front parts.
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        view = self._detect_view_direction(image)
        logger.info(f"[M3] Heuristic view direction: {view}")

        # ── FRONT VIEW ZONES ──────────────────────────────────────────────
        front_zones = {
            "front_bumper":          (0.0,  0.60, 1.0,  1.0),
            "grille":                (0.25, 0.65, 0.75, 0.75),
            "hood":                  (0.1,  0.30, 0.9,  0.65),
            "front_left_fender":     (0.0,  0.35, 0.35, 0.70),
            "front_right_fender":    (0.65, 0.35, 1.0,  0.70),
            "front_left_door":       (0.0,  0.20, 0.40, 0.60),
            "front_right_door":      (0.60, 0.20, 1.0,  0.60),
            "windshield":            (0.15, 0.05, 0.85, 0.35),
            "roof":                  (0.2,  0.0,  0.8,  0.20),
            "front_left_headlight":  (0.0,  0.50, 0.25, 0.70),
            "front_right_headlight": (0.75, 0.50, 1.0,  0.70),
            "left_side_mirror":      (0.0,  0.25, 0.15, 0.40),
            "right_side_mirror":     (0.85, 0.25, 1.0,  0.40),
        }

        # ── REAR VIEW ZONES ───────────────────────────────────────────────
        rear_zones = {
            # Primary damage area — full bottom
            "rear_bumper":           (0.0,  0.60, 1.0,  1.0),
            # Boot/trunk lid covers most of the middle area
            "trunk":                 (0.10, 0.25, 0.90, 0.70),
            # Rear quarter panels on either side
            "rear_left_fender":      (0.0,  0.30, 0.30, 0.80),
            "rear_right_fender":     (0.70, 0.30, 1.0,  0.80),
            # Rear window / rear windscreen
            "rear_window":           (0.15, 0.05, 0.85, 0.35),
            "roof":                  (0.2,  0.0,  0.8,  0.20),
            # Tail lights (corner positions)
            "rear_left_taillight":   (0.0,  0.45, 0.22, 0.72),
            "rear_right_taillight":  (0.78, 0.45, 1.0,  0.72),
            # Rear doors visible on either side
            "rear_left_door":        (0.0,  0.20, 0.35, 0.55),
            "rear_right_door":       (0.65, 0.20, 1.0,  0.55),
        }

        # ── SIDE VIEW ZONES ───────────────────────────────────────────────
        side_zones = {
            "front_left_door":       (0.0,  0.25, 0.28, 0.75),
            "rear_left_door":        (0.25, 0.25, 0.55, 0.75),
            "front_left_fender":     (0.0,  0.35, 0.18, 0.70),
            "rear_left_fender":      (0.55, 0.30, 0.78, 0.70),
            "front_bumper":          (0.0,  0.40, 0.12, 0.90),
            "rear_bumper":           (0.88, 0.40, 1.0,  0.90),
            "hood":                  (0.0,  0.10, 0.35, 0.40),
            "trunk":                 (0.65, 0.10, 1.0,  0.40),
            "roof":                  (0.05, 0.0,  0.95, 0.25),
            "front_left_headlight":  (0.0,  0.40, 0.10, 0.60),
            "rear_left_taillight":   (0.90, 0.40, 1.0,  0.65),
            "front_left_wheel":      (0.05, 0.60, 0.28, 1.0),
            "rear_left_wheel":       (0.55, 0.60, 0.80, 1.0),
        }

        zone_map = {"front": front_zones, "rear": rear_zones, "side": side_zones}
        zones = zone_map.get(view, front_zones)

        parts = []
        for part_name, (rx1, ry1, rx2, ry2) in zones.items():
            x1, y1 = int(rx1 * w), int(ry1 * h)
            x2, y2 = int(rx2 * w), int(ry2 * h)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            zone_edges = edges[y1:y2, x1:x2]
            if zone_edges.size == 0:
                continue
            edge_density = np.sum(zone_edges > 0) / zone_edges.size

            if edge_density > 0.01:
                conf_heuristic = float(min(max(edge_density * 5, 0.50), 0.85))
                parts.append({
                    "name": part_name,
                    "bounding_box": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": float(f"{conf_heuristic:.4f}"),
                    "mask_path": None,
                    "view": view,
                })

        # Always include whole-vehicle bbox as fallback
        parts.append({
            "name": "vehicle_body",
            "bounding_box": [0.0, 0.0, float(w), float(h)],
            "confidence": 0.95,
            "mask_path": None,
            "view": view,
        })

        logger.info(f"Heuristic segmentation ({view} view) detected {len(parts)} parts")
        return parts

    def is_available(self) -> bool:
        """Check if segmenter has real model loaded."""
        return self.model is not None

    def get_part_criticality(self, part_name: str) -> str:
        """Get criticality level for a part name."""
        return PART_CRITICALITY.get(part_name, "medium")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        info = {
            "model_type": self.model_type,
            "model_available": self.model is not None,
        }
        
        if self.model is not None and hasattr(self.model, 'ckpt_path'):
            model_path = Path(self.model.ckpt_path)
            info["model_path"] = str(model_path)
            info["model_name"] = model_path.name
            info["model_size_mb"] = round(model_path.stat().st_size / (1024 * 1024), 2)
            
            # Try to get epoch info from parent directory
            if "runs" in str(model_path):
                run_dir = model_path.parent.parent
                results_csv = run_dir / "results.csv"
                if results_csv.exists():
                    try:
                        import csv
                        with open(results_csv, 'r') as f:
                            reader = csv.reader(f)
                            rows = list(reader)
                            if len(rows) > 1:
                                info["epochs_trained"] = len(rows) - 1
                    except:
                        pass
        
        if self.model is not None and hasattr(self.model, 'names'):
            info["num_classes"] = len(self.model.names)
            info["classes"] = list(self.model.names.values())
        
        return info
