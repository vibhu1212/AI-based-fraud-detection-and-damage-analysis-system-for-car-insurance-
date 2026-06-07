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
                MODELS_DIR / "yolo26m_parts_seg.pt",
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
            # Apply semantic refiner clean up and corrections to YOLO output
            parts = self._clean_and_correct_predictions(parts, image)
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
                            "wheel": "wheel"
                        }
                        name = name_mapping.get(raw_name, raw_name)

                        polygon = None
                        if result.masks is not None and len(result.masks) > i:
                            # Use raw binary mask to extract clean, disconnected contours
                            h_img, w_img = image.shape[:2]
                            mask_tensor = result.masks.data[i].cpu().numpy()
                            # Resize mask to original image size
                            resized = cv2.resize(mask_tensor, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
                            _, binary_mask = cv2.threshold(resized, 0.5, 255, cv2.THRESH_BINARY)
                            binary_mask = binary_mask.astype(np.uint8)
                            
                            # Find all contours (disconnected components)
                            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            
                            # Calculate area for each contour with len(c) >= 3
                            contour_data = []
                            for c in contours:
                                if len(c) >= 3:
                                    area = cv2.contourArea(c)
                                    contour_data.append((c, area))
                            
                            if contour_data:
                                max_area = max(area for _, area in contour_data)
                                
                                # Filter out minor disconnected contours (islands / noise bleeding)
                                surviving_contours = []
                                for c, area in contour_data:
                                    # Hard floor of 100 pixels, and 1.5% of max area
                                    if area >= 100 and area >= 0.015 * max_area:
                                        surviving_contours.append(c)
                                
                                # Fallback: if no contours survive, keep the largest one to not lose prediction
                                if not surviving_contours:
                                    largest_idx = np.argmax([area for _, area in contour_data])
                                    surviving_contours = [contour_data[largest_idx][0]]
                                
                                # Clean and collect polygons (list of list of [x, y])
                                polygon_contours = [c.squeeze(1).tolist() for c in surviving_contours]
                                if polygon_contours:
                                    polygon = polygon_contours
                                    
                                    # Dynamically recompute a tight bounding box strictly fitting the surviving contours
                                    xs = []
                                    ys = []
                                    for c in surviving_contours:
                                        pts = c.reshape(-1, 2)
                                        xs.extend(pts[:, 0].tolist())
                                        ys.extend(pts[:, 1].tolist())
                                    if xs and ys:
                                        x1 = float(min(xs))
                                        y1 = float(min(ys))
                                        x2 = float(max(xs))
                                        y2 = float(max(ys))

                        if not polygon:
                            polygon = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]

                        parts.append({
                            "name": name,
                            "bounding_box": [x1, y1, x2, y2],
                            "confidence": float(f"{conf:.4f}"),
                            "mask_path": None,
                            "polygon": polygon
                        })

            return parts
        except Exception as e:
            logger.error(f"YOLO segmentation failed: {e}")
            return self._segment_heuristic(image)

    def _clean_and_correct_predictions(self, parts: List[Dict], image: np.ndarray) -> List[Dict]:
        """
        Apply semantic corrections to clean up classification errors using spatial priors,
        color analysis, and view-aware constraints.
        """
        if not parts:
            return parts

        h_img, w_img = image.shape[:2]

        # 1. Determine view direction using predictions
        front_indicators = ["front_bumper", "hood", "windshield", "front_left_headlight", "front_right_headlight"]
        rear_indicators = ["rear_bumper", "trunk", "rear_window", "rear_left_taillight", "rear_right_taillight"]
        
        front_conf = sum(p["confidence"] for p in parts if p["name"] in front_indicators)
        rear_conf = sum(p["confidence"] for p in parts if p["name"] in rear_indicators)
        
        if front_conf > rear_conf + 0.2:
            view = "front"
        elif rear_conf > front_conf + 0.2:
            view = "rear"
        else:
            view = self._detect_view_direction(image)

        logger.info(f"[M3] Semantic refiner view detection: {view} (front={front_conf:.2f}, rear={rear_conf:.2f})")

        cleaned = []
        for part in parts:
            name = part["name"]
            bbox = part["bounding_box"]
            polygon = part["polygon"]
            conf = part["confidence"]

            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # Analyze colors in the polygon to detect red taillight dominance
            is_red_dominant = False
            if any(k in name for k in ["light", "taillight", "headlight"]):
                try:
                    mask = np.zeros((h_img, w_img), dtype=np.uint8)
                    if polygon and len(polygon) > 0:
                        contours_list = [polygon] if isinstance(polygon[0][0], (int, float)) else polygon
                        for contour in contours_list:
                            if len(contour) >= 3:
                                pts = np.array(contour, dtype=np.int32).reshape((-1, 1, 2))
                                cv2.fillPoly(mask, [pts], 255)
                    else:
                        cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, -1)

                    mean_val = cv2.mean(image, mask=mask)
                    b, g, r = mean_val[:3]
                    # Strong red color signature (Brake lights are vivid red)
                    if r > b * 1.30 and r > g * 1.30:
                        is_red_dominant = True
                except Exception as e:
                    logger.warning(f"[M3] Color analysis failed: {e}")

            # Apply semantic refiner correction rules
            
            # Rule A: Correct taillight/headlight classification based on red color
            if name in ["front_left_headlight", "front_right_headlight"] and is_red_dominant:
                new_name = "rear_left_taillight" if "left" in name else "rear_right_taillight"
                logger.info(f"[M3] Correcting {name} -> {new_name} due to Red Dominance")
                part["name"] = new_name
                name = new_name
            elif name in ["rear_left_taillight", "rear_right_taillight"] and not is_red_dominant and view == "front":
                new_name = "front_left_headlight" if "left" in name else "front_right_headlight"
                logger.info(f"[M3] Correcting {name} -> {new_name} due to lack of Red Dominance in front view")
                part["name"] = new_name
                name = new_name

            # Rule B: View direction enforcement
            if view == "rear":
                if name == "windshield":
                    logger.info("[M3] Rear view correction: windshield -> rear_window")
                    part["name"] = "rear_window"
                    name = "rear_window"
                elif name == "front_bumper":
                    logger.info("[M3] Rear view correction: front_bumper -> rear_bumper")
                    part["name"] = "rear_bumper"
                    name = "rear_bumper"
                elif name in ["front_left_headlight", "front_right_headlight"]:
                    new_name = "rear_left_taillight" if "left" in name else "rear_right_taillight"
                    logger.info(f"[M3] Rear view correction: {name} -> {new_name}")
                    part["name"] = new_name
                    name = new_name
            elif view == "front":
                if name == "rear_window":
                    logger.info("[M3] Front view correction: rear_window -> windshield")
                    part["name"] = "windshield"
                    name = "windshield"
                elif name == "rear_bumper":
                    logger.info("[M3] Front view correction: rear_bumper -> front_bumper")
                    part["name"] = "front_bumper"
                    name = "front_bumper"
                elif name in ["rear_left_taillight", "rear_right_taillight"] and not is_red_dominant:
                    new_name = "front_left_headlight" if "left" in name else "front_right_headlight"
                    logger.info(f"[M3] Front view correction: {name} -> {new_name}")
                    part["name"] = new_name
                    name = new_name

            # Rule C: Handle cracked/textured windshield classified as hood
            if name == "hood" and cy < h_img * 0.45:
                logger.info("[M3] Spatial correction: hood -> windshield based on upper-region centroid")
                part["name"] = "windshield"
                name = "windshield"

            # Rule D: Spatial mapping for general "wheel" tags to specific wheel parts
            if name == "wheel":
                if cx < w_img * 0.5:
                    if view == "rear":
                        new_name = "rear_left_wheel"
                    else:
                        new_name = "front_left_wheel"
                else:
                    if view == "rear":
                        new_name = "rear_right_wheel"
                    else:
                        new_name = "front_right_wheel"
                logger.info(f"[M3] Wheel mapping: wheel -> {new_name}")
                part["name"] = new_name
                name = new_name

            cleaned.append(part)

        return cleaned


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
                    "polygon": [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]
                })

        # Always include whole-vehicle bbox as fallback
        parts.append({
            "name": "vehicle_body",
            "bounding_box": [0.0, 0.0, float(w), float(h)],
            "confidence": 0.95,
            "mask_path": None,
            "view": view,
            "polygon": [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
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

    def infer_internal_parts(self, parts: List[Dict], damages: List[Dict], image_shape: Tuple[int, int]) -> List[Dict]:
        """
        Intelligently estimate/predict the presence and visibility of internal parts
        based on detected damages and external part deformities.
        
        This prevents impossible hallucinations and ensures structural justification.
        """
        h, w = image_shape
        inferred = list(parts)  # Copy existing parts
        
        # Check if we already have certain internal parts to avoid duplicates
        existing_names = {p["name"] for p in parts}
        
        # We look for severe/moderate damages in specific areas to justify inferring internal parts
        front_damage_sev = 0.0
        suspension_damage_sev = 0.0
        cabin_damage_sev = 0.0
        rear_damage_sev = 0.0
        
        # Bbox tracking to align internal parts with damaged external parts
        front_dmg_bbox = None
        wheel_dmg_bbox = None
        cabin_dmg_bbox = None
        rear_dmg_bbox = None
        
        severity_map = {"minor": 0.3, "moderate": 0.6, "severe": 0.9, "totalled": 1.0}
        
        for dmg in damages:
            part = dmg.get("part", "unknown")
            dmg_type = dmg.get("damage_type", "unknown")
            sev_str = dmg.get("severity", "moderate")
            sev_val = severity_map.get(sev_str, 0.5) * dmg.get("confidence", 1.0)
            
            bbox = dmg.get("bounding_box", [0, 0, 0, 0])
            
            # 1. Front Impact (bumper/grille/hood)
            if part in ["front_bumper", "grille", "hood"] or (part == "unknown" and bbox[1] > h * 0.4 and bbox[3] > h * 0.6 and bbox[0] > w * 0.1 and bbox[2] < w * 0.9):
                if sev_val > front_damage_sev:
                    front_damage_sev = sev_val
                    front_dmg_bbox = bbox
                    
            # 2. Wheel/Suspension/Fender Impact
            if part in ["front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel", "front_left_fender", "front_right_fender", "rear_left_fender", "rear_right_fender"]:
                if sev_val > suspension_damage_sev:
                    suspension_damage_sev = sev_val
                    wheel_dmg_bbox = bbox
                    
            # 3. Rear Impact (rear bumper/trunk)
            if part in ["rear_bumper", "trunk", "tailgate"]:
                if sev_val > rear_damage_sev:
                    rear_damage_sev = sev_val
                    rear_dmg_bbox = bbox
                    
            # 4. Cabin Impact (doors, roof, pillars)
            if part in ["front_left_door", "front_right_door", "rear_left_door", "rear_right_door", "windshield", "rear_window", "roof"]:
                if sev_val > cabin_damage_sev:
                    cabin_damage_sev = sev_val
                    cabin_dmg_bbox = bbox

        # --- Rule 1: Front bumper cover or grille is heavily damaged -> Infer Radiator, AC Condenser, Cooling Fan, Front Radar Sensor
        # Structurally justified: AC Condenser sits in front, Radiator in middle, Cooling Fan behind it. Radar is typically in the grille/bumper.
        if front_damage_sev >= 0.5:
            # Determine reference bbox (use front bumper/grille bbox, or front part of the vehicle)
            ref_box = front_dmg_bbox
            if ref_box is None:
                # Find front bumper/grille part
                for p in parts:
                    if p["name"] in ["front_bumper", "grille"]:
                        ref_box = p["bounding_box"]
                        break
            
            if ref_box is not None:
                rx1, ry1, rx2, ry2 = ref_box
                rw = rx2 - rx1
                rh = ry2 - ry1
                
                # A. AC Condenser (in front, sits inside bumper/grille area)
                if "AC Condenser" not in existing_names:
                    # Centered inside reference box
                    cx1 = rx1 + rw * 0.2
                    cx2 = rx2 - rw * 0.2
                    cy1 = ry1 + rh * 0.1
                    cy2 = ry2 - rh * 0.2
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "AC Condenser",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{front_damage_sev * 0.95:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Inferred from severe front bumper/grille impact"
                    })
                    
                # B. Radiator (behind condenser)
                if "Radiator" not in existing_names:
                    cx1 = rx1 + rw * 0.15
                    cx2 = rx2 - rw * 0.15
                    cy1 = ry1 + rh * 0.05
                    cy2 = ry2 - rh * 0.15
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Radiator",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{front_damage_sev * 0.90:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Inferred from structural front-end damage"
                    })
                    
                # C. Cooling Fan Assembly (behind radiator)
                if "Cooling Fan Assembly" not in existing_names:
                    cx1 = rx1 + rw * 0.3
                    cx2 = rx2 - rw * 0.3
                    cy1 = ry1 + rh * 0.15
                    cy2 = ry2 - rh * 0.25
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Cooling Fan Assembly",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{front_damage_sev * 0.85:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Implied mechanical exposure behind damaged radiator"
                    })
                    
                # D. Front Radar Sensor (mounted on grille/bumper)
                if "Front Radar Sensor" not in existing_names:
                    # Centered, small box
                    cx1 = rx1 + rw * 0.45
                    cx2 = rx2 - rw * 0.45
                    cy1 = ry1 + rh * 0.4
                    cy2 = ry2 - rh * 0.4
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Front Radar Sensor",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{front_damage_sev * 0.80:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Inferred proximity to front bumper impact point"
                    })

        # --- Rule 2: Suspension/Wheel Impact -> Shock Absorber / Strut, Front Control Arm, CV Axle Joint
        if suspension_damage_sev >= 0.5:
            ref_box = wheel_dmg_bbox
            if ref_box is None:
                for p in parts:
                    if "wheel" in p["name"] or "fender" in p["name"]:
                        ref_box = p["bounding_box"]
                        break
            
            if ref_box is not None:
                rx1, ry1, rx2, ry2 = ref_box
                rw = rx2 - rx1
                rh = ry2 - ry1
                
                # A. Shock Absorber / Strut (sits vertically above and behind wheel center)
                if "Shock Absorber / Strut" not in existing_names:
                    # Shifted slightly inward and upward
                    cx1 = rx1 + rw * 0.2
                    cx2 = rx2 - rw * 0.2
                    cy1 = ry1 - rh * 0.4
                    cy2 = ry1 + rh * 0.3
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Shock Absorber / Strut",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{suspension_damage_sev * 0.88:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Inferred suspension damage from wheel/fender impact"
                    })
                    
                # B. Front Control Arm (bottom of the wheel assembly, horizontal)
                if "Front Control Arm" not in existing_names:
                    cx1 = rx1 + rw * 0.1
                    cx2 = rx2 - rw * 0.1
                    cy1 = ry2 - rh * 0.2
                    cy2 = ry2 + rh * 0.1
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Front Control Arm",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{suspension_damage_sev * 0.85:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Inferred lower suspension damage"
                    })
                    
                # C. CV Axle Joint (connected to wheel hub)
                if "CV Axle Joint" not in existing_names:
                    cx1 = rx1 + rw * 0.3
                    cx2 = rx2 - rw * 0.3
                    cy1 = ry1 + rh * 0.3
                    cy2 = ry2 - rh * 0.3
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "CV Axle Joint",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{suspension_damage_sev * 0.80:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Inferred drive axle exposure at wheel hub"
                    })

        # --- Rule 3: Rear Impact -> Exhaust Muffler, Ultrasonic Parking Sensors
        if rear_damage_sev >= 0.5:
            ref_box = rear_dmg_bbox
            if ref_box is None:
                for p in parts:
                    if p["name"] == "rear_bumper":
                        ref_box = p["bounding_box"]
                        break
            
            if ref_box is not None:
                rx1, ry1, rx2, ry2 = ref_box
                rw = rx2 - rx1
                rh = ry2 - ry1
                
                # A. Exhaust Muffler (lower left/right of rear bumper)
                if "Exhaust Muffler" not in existing_names:
                    cx1 = rx1 + rw * 0.1
                    cx2 = rx1 + rw * 0.3
                    cy1 = ry2 - rh * 0.15
                    cy2 = ry2 + rh * 0.1
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Exhaust Muffler",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{rear_damage_sev * 0.90:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Exhaust system exposure from rear bumper impact"
                    })
                    
                # B. Ultrasonic Parking Sensors (embedded in rear bumper)
                if "Ultrasonic Parking Sensors" not in existing_names:
                    cx1 = rx1 + rw * 0.05
                    cx2 = rx2 - rw * 0.05
                    cy1 = ry1 + rh * 0.4
                    cy2 = ry2 - rh * 0.4
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Ultrasonic Parking Sensors",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{rear_damage_sev * 0.85:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Sensor cluster in rear bumper cover"
                    })

        # --- Rule 4: Cabin Front/Side Impact -> Steering Wheel Airbag, Dashboard Airbag, Curtain Airbags, ADAS Windshield Camera
        if cabin_damage_sev >= 0.5:
            ref_box = cabin_dmg_bbox
            if ref_box is None:
                for p in parts:
                    if "door" in p["name"] or p["name"] == "windshield":
                        ref_box = p["bounding_box"]
                        break
            
            if ref_box is not None:
                rx1, ry1, rx2, ry2 = ref_box
                rw = rx2 - rx1
                rh = ry2 - ry1
                
                # A. ADAS Windshield Camera (if windshield is damaged/impacted)
                is_windshield_damaged = any(d.get("part") == "windshield" for d in damages)
                if is_windshield_damaged and "ADAS Windshield Camera" not in existing_names:
                    # Top center of windshield
                    w_box = None
                    for p in parts:
                        if p["name"] == "windshield":
                            w_box = p["bounding_box"]
                            break
                    if w_box is not None:
                        wx1, wy1, wx2, wy2 = w_box
                        ww = wx2 - wx1
                        wh = wy2 - wy1
                        cx1 = wx1 + ww * 0.45
                        cx2 = wx2 - ww * 0.45
                        cy1 = wy1
                        cy2 = wy1 + wh * 0.15
                        poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                        inferred.append({
                            "name": "ADAS Windshield Camera",
                            "bounding_box": [cx1, cy1, cx2, cy2],
                            "confidence": float(f"{cabin_damage_sev * 0.92:.4f}"),
                            "mask_path": None,
                            "polygon": poly,
                            "inferred": True,
                            "justification": "Upper windshield sensor area impact"
                        })
                
                # B. Safety Airbags deployment regions (curtain vs dashboard/steering)
                # Severe side door impact -> Curtain Airbags (Roof)
                is_side_impact = any(p in ["front_left_door", "front_right_door", "rear_left_door", "rear_right_door", "roof"] for p in [d.get("part") for d in damages])
                if is_side_impact and "Curtain Airbags (Roof)" not in existing_names:
                    # Top of doors / roofline
                    cx1 = rx1
                    cx2 = rx2
                    cy1 = ry1 - rh * 0.1
                    cy2 = ry1 + rh * 0.2
                    poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                    inferred.append({
                        "name": "Curtain Airbags (Roof)",
                        "bounding_box": [cx1, cy1, cx2, cy2],
                        "confidence": float(f"{cabin_damage_sev * 0.85:.4f}"),
                        "mask_path": None,
                        "polygon": poly,
                        "inferred": True,
                        "justification": "Cabin lateral intrusion implies curtain airbag deployment zone"
                    })
                
                # Severe front windshield/hood/dashboard impact -> Steering Wheel & Dashboard Airbags
                is_front_cabin_impact = any(p in ["windshield", "hood", "front_bumper"] for p in [d.get("part") for d in damages])
                if is_front_cabin_impact:
                    if "Steering Wheel Airbag" not in existing_names:
                        cx1 = w * 0.35
                        cx2 = w * 0.45
                        cy1 = h * 0.50
                        cy2 = h * 0.60
                        poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                        inferred.append({
                            "name": "Steering Wheel Airbag",
                            "bounding_box": [cx1, cy1, cx2, cy2],
                            "confidence": float(f"{cabin_damage_sev * 0.88:.4f}"),
                            "mask_path": None,
                            "polygon": poly,
                            "inferred": True,
                            "justification": "Front collision implies steering wheel airbag deployment"
                        })
                    if "Dashboard Airbag" not in existing_names:
                        cx1 = w * 0.55
                        cx2 = w * 0.70
                        cy1 = h * 0.48
                        cy2 = h * 0.58
                        poly = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]]
                        inferred.append({
                            "name": "Dashboard Airbag",
                            "bounding_box": [cx1, cy1, cx2, cy2],
                            "confidence": float(f"{cabin_damage_sev * 0.85:.4f}"),
                            "mask_path": None,
                            "polygon": poly,
                            "inferred": True,
                            "justification": "Front collision implies passenger dashboard airbag deployment"
                        })
                        
        return inferred
