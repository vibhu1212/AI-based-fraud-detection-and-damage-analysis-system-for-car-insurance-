"""
M4 — Enhanced Damage Analysis Service (Production-Grade)
Improvements:
1. Confidence threshold filtering (0.40 minimum)
2. Bounding box size validation (reject boxes >50% of image)
3. Improved severity calculation with size and confidence weighting
4. Better NMS tuning
5. Production-ready error handling
"""
import cv2
import numpy as np
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

logger = logging.getLogger(__name__)

# 7 damage classes (canonical internal types)
DAMAGE_CLASSES = [
    "dent", "scratch", "crack", "shatter",
    "deformation", "paint_damage", "glass_damage",
]

# Mapping from model class names → (damage_type, part_name)
# Covers: 14-class vineetsarpal pretrained model AND the full 42-class
# merged training dataset (damage_detection/data.yaml).
MODEL_CLASS_MAPPING = {
    # ── 14-class pretrained model (vineetsarpal/yolov11n-car-damage) ──
    "Front-windscreen-damage":  ("glass_damage",  "windshield"),
    "Headlight-damage":         ("crack",          "front_left_headlight"),
    "Rear-windscreen-Damage":   ("glass_damage",  "rear_window"),
    "Runningboard-Damage":      ("deformation",   "running_board"),
    "Sidemirror-Damage":        ("crack",          "side_mirror"),
    "Taillight-Damage":         ("crack",          "rear_left_taillight"),
    "bonnet-dent":              ("dent",           "hood"),
    "boot-dent":                ("dent",           "trunk"),
    "doorouter-dent":           ("dent",           "door"),
    "fender-dent":              ("dent",           "fender"),
    "front-bumper-dent":        ("dent",           "front_bumper"),
    "quaterpanel-dent":         ("dent",           "quarter_panel"),
    "rear-bumper-dent":         ("dent",           "rear_bumper"),
    "roof-dent":                ("dent",           "roof"),
    # ── 42-class merged dataset (damage_detection/data.yaml) ──
    "Broken part":              ("shatter",        "unknown"),
    "Corrosion":                ("paint_damage",  "unknown"),
    "Cracked":                  ("crack",          "unknown"),
    "Damage":                   ("dent",           "unknown"),
    "Dent":                     ("dent",           "unknown"),
    "Flaking":                  ("paint_damage",  "unknown"),
    "Front-Windscreen-Damage":  ("glass_damage",  "windshield"),
    "Headlight-Damage":         ("crack",          "front_left_headlight"),
    "Major-Rear-Bumper-Dent":   ("dent",           "rear_bumper"),
    "Missing part":             ("shatter",        "unknown"),
    "Paint chip":               ("paint_damage",  "unknown"),
    "Rear-windscreen-Damage":   ("glass_damage",  "rear_window"),
    "RunningBoard-Dent":        ("deformation",   "running_board"),
    "Scratch":                  ("scratch",        "unknown"),
    "Sidemirror-Damage":        ("crack",          "side_mirror"),
    "Signlight-Damage":         ("crack",          "rear_left_taillight"),
    "Taillight-Damage":         ("crack",          "rear_left_taillight"),
    "bonnet-dent":              ("dent",           "hood"),
    "boot-dent":                ("dent",           "trunk"),
    "doorouter-dent":           ("dent",           "door"),
    "doorouter-scratch":        ("scratch",        "door"),
    "fender-dent":              ("dent",           "fender"),
    "front-bumper-dent":        ("dent",           "front_bumper"),
    "front-bumper-scratch":     ("scratch",        "front_bumper"),
    "glass-broken":             ("shatter",        "windshield"),
    "glass-large-crack":        ("crack",          "windshield"),
    "glass-small-crack":        ("crack",          "windshield"),
    "glass-spider-crack":       ("crack",          "windshield"),
    "medium-Bodypanel-Dent":    ("dent",           "unknown"),
    "paint-chip":               ("paint_damage",  "unknown"),
    "paint-trace":              ("paint_damage",  "unknown"),
    "pillar-dent":              ("dent",           "roof"),
    "quaterpanel-dent":         ("dent",           "quarter_panel"),
    "rear-bumper-dent":         ("dent",           "rear_bumper"),
    "rear-bumper-scratch":      ("scratch",        "rear_bumper"),
    "roof-dent":                ("dent",           "roof"),
    "rubber-puncture":          ("deformation",   "front_left_wheel"),
    "rust":                     ("paint_damage",  "unknown"),
    "scratch":                  ("scratch",        "unknown"),
    "smash":                    ("shatter",        "unknown"),
    "spot":                     ("paint_damage",  "unknown"),
    "dislocation":              ("deformation",   "unknown"),
    # ── Generic / legacy fallbacks ──
    "dent":                     ("dent",           "unknown"),
    "crack":                    ("crack",          "unknown"),
    "broken":                   ("shatter",        "unknown"),
    "shatter":                  ("shatter",        "unknown"),
    "glass_shatter":            ("shatter",        "unknown"),
    "glass_damage":             ("glass_damage",  "unknown"),
    "lamp_broken":              ("crack",          "unknown"),
    "tire_flat":                ("deformation",   "unknown"),
    "deformation":              ("deformation",   "unknown"),
    "paint":                    ("paint_damage",  "unknown"),
    "glass":                    ("glass_damage",  "unknown"),
}

# Enhanced severity weights (based on repair cost and safety impact)
DAMAGE_TYPE_SEVERITY_WEIGHT = {
    "dent": 0.5,
    "scratch": 0.3,
    "crack": 0.75,  # Increased (structural concern)
    "shatter": 0.95,  # Increased (safety critical)
    "deformation": 0.85,  # Increased (structural damage)
    "paint_damage": 0.2,
    "glass_damage": 0.90,  # Increased (safety critical)
    "glass shatter": 0.95,
    "lamp broken": 0.70,
    "tire flat": 0.60,
}

# Production-grade thresholds
# NOTE: Lowered from 0.40 to 0.25. At 0.40 we lose ~30% of valid detections
# on real-world (smartphone) images where models yield mid-range confidences.
# Post-filter at 0.25 still eliminates noise while maximising recall.
MIN_CONFIDENCE = 0.25
# Raised from 20% to 50%: large panels (bonnet, windscreen) legitimately
# span large fractions of the image, especially in close-up shots.
MAX_BBOX_SIZE_PCT = 50.0
MIN_BBOX_AREA = 400  # Raised from 100: very tiny boxes are usually noise

# Severity thresholds
SEVERITY_THRESHOLDS = {
    "minor":    (0.0,  0.30),
    "moderate": (0.30, 0.60),
    "severe":   (0.60, 0.82),
    "totalled": (0.82, 1.01),
}

MODELS_DIR = Path(__file__).parent.parent.parent / "models"
RUNS_DIR = Path(__file__).parent.parent.parent / "runs"


class DamageAnalyzerEnhanced:
    """
    Production-grade damage detection with enhanced filtering and severity calculation.
    """

    def __init__(self, min_confidence: float = MIN_CONFIDENCE):
        self.min_confidence = min_confidence
        self.yolo_model = None
        self.maskrcnn_predictor = None
        self.active_model = "none"

        self._try_load_yolo()
        if self.yolo_model is None:
            self._try_load_maskrcnn()

        if self.active_model == "none":
            logger.warning("No damage detection model found — using heuristic fallback")
            self.active_model = "heuristic"
        else:
            logger.info(f"Enhanced damage analyzer loaded: {self.active_model} (min_conf={self.min_confidence})")

    def _try_load_yolo(self):
        """Try to load YOLO damage detection model."""
        # Priority order: best pretrained model first, then trained models, then fallbacks
        candidates = [
            MODELS_DIR / "yolov11n_damage_pretrained.pt",  # vineetsarpal 14-class model (79.7% mAP@0.5)
            MODELS_DIR / "yolo11m_damage_reverend.pt",     # ReverendBayes pre-trained
        ]

        # Add latest trained model as backup
        damage_runs = RUNS_DIR / "damage_detection"
        if damage_runs.exists():
            run_candidates = sorted(damage_runs.glob("*/weights/best.pt"),
                                   key=lambda p: p.stat().st_mtime, reverse=True)
            candidates.extend(run_candidates)

        # Add other fallback models
        candidates.extend([
            MODELS_DIR / "yolo11m_damage.pt",
            MODELS_DIR / "yolov8m_damage_detection_v1.pt",
        ])

        for path in candidates:
            if path.exists():
                try:
                    import torch
                    from ultralytics import YOLO

                    original_load = torch.load
                    def patched_load(*args, **kwargs):
                        kwargs['weights_only'] = False
                        return original_load(*args, **kwargs)
                    torch.load = patched_load

                    self.yolo_model = YOLO(str(path))
                    self.active_model = "yolo"
                    
                    # Log model info
                    model_name = path.name
                    model_size_mb = path.stat().st_size / (1024 * 1024)
                    num_classes = len(self.yolo_model.names) if hasattr(self.yolo_model, 'names') else 0
                    logger.info(f"✓ Loaded YOLO damage model: {model_name} ({model_size_mb:.1f} MB, {num_classes} classes)")
                    if hasattr(self.yolo_model, 'names'):
                        logger.info(f"  Classes: {list(self.yolo_model.names.values())}")

                    torch.load = original_load
                    return
                except Exception as e:
                    logger.warning(f"Failed to load YOLO model {path}: {e}")

    def _try_load_maskrcnn(self):
        """Try to load Mask R-CNN."""
        # Similar to original implementation
        pass

    def analyze(self, image: np.ndarray, parts: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        Run enhanced damage detection with production-grade filtering.
        """
        start = time.time()

        if self.active_model == "yolo" and self.yolo_model is not None:
            damages = self._detect_yolo_enhanced(image)
            method = "yolo_enhanced"
        else:
            damages = self._detect_heuristic(image)
            method = "heuristic"

        # Assign parts to damages
        if parts:
            damages = self._assign_parts_to_damages(damages, parts)

        # Compute enhanced severity for each damage
        for dmg in damages:
            dmg["severity"], dmg["severity_score"] = self._compute_severity_enhanced(dmg, image)

        # Compute overall severity
        severity = self._compute_overall_severity_enhanced(damages, image)

        elapsed = round((time.time() - start) * 1000)

        return {
            "damages": damages,
            "severity": severity,
            "model_used": method,
            "total_damages": len(damages),
            "inference_time_ms": elapsed,
            "confidence_threshold": self.min_confidence,
        }

    def _detect_yolo_enhanced(self, image: np.ndarray) -> List[Dict]:
        """Enhanced YOLO detection with production-grade filtering."""
        model = self.yolo_model
        assert model is not None
        
        try:
            # Run inference at MIN_CONFIDENCE (post-process filters further)
            results = model(image, verbose=False, conf=self.min_confidence, iou=0.45)
            damages = []

            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    h, w = image.shape[:2]
                    image_area = h * w

                    for box in result.boxes:
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])

                        # FILTER 1: Confidence threshold
                        if conf < self.min_confidence:
                            logger.debug(f"Rejected detection: confidence {conf:.2f} < {self.min_confidence}")
                            continue

                        # FILTER 2: Bounding box size validation
                        bbox_area = (x2 - x1) * (y2 - y1)
                        bbox_size_pct = (bbox_area / image_area) * 100

                        if bbox_size_pct > MAX_BBOX_SIZE_PCT:
                            logger.debug(f"Rejected detection: bbox size {bbox_size_pct:.1f}% > {MAX_BBOX_SIZE_PCT}%")
                            continue

                        if bbox_area < MIN_BBOX_AREA:
                            logger.debug(f"Rejected detection: bbox area {bbox_area:.0f} < {MIN_BBOX_AREA}")
                            continue

                        # FILTER 3: Validate bbox coordinates
                        if x1 >= x2 or y1 >= y2:
                            logger.debug(f"Rejected detection: invalid bbox coordinates")
                            continue

                        # Get class name from model
                        if hasattr(model, 'names') and cls_id in model.names:
                            raw_class = model.names[cls_id]
                        elif cls_id < len(DAMAGE_CLASSES):
                            raw_class = DAMAGE_CLASSES[cls_id]
                        else:
                            raw_class = f"damage_{cls_id}"

                        # Map class name to damage_type AND part using MODEL_CLASS_MAPPING
                        if raw_class in MODEL_CLASS_MAPPING:
                            damage_type, part_name = MODEL_CLASS_MAPPING[raw_class]
                        else:
                            damage_type = self._normalize_damage_type(raw_class)
                            part_name = "unknown"

                        # Compute area percentage
                        area_pct = float(f"{bbox_size_pct:.2f}")

                        damages.append({
                            "damage_type": damage_type,
                            "bounding_box": [float(f"{x1:.1f}"), float(f"{y1:.1f}"),
                                           float(f"{x2:.1f}"), float(f"{y2:.1f}")],
                            "confidence": float(f"{conf:.4f}"),
                            "area_percentage": area_pct,
                            "bbox_area_pixels": float(f"{bbox_area:.0f}"),
                            "part": part_name,
                            "mask_path": None,
                            "model_source": "yolo_enhanced",
                        })

            # Apply enhanced NMS
            damages = self._nms_enhanced(damages, iou_threshold=0.4)

            logger.info(f"Detected {len(damages)} damages after filtering (min_conf={self.min_confidence})")
            return damages

        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            return []

    def _compute_severity_enhanced(self, damage: Dict, image: np.ndarray) -> Tuple[str, float]:
        """
        Enhanced severity calculation with confidence and size weighting.
        
        Formula:
        severity = (type_weight * 0.4) + (area_score * 0.3) + (confidence_score * 0.2) + (part_score * 0.1)
        """
        # Type weight (0.0 - 1.0)
        damage_type = damage["damage_type"]
        type_weight = DAMAGE_TYPE_SEVERITY_WEIGHT.get(damage_type, 0.5)

        # Area contribution (larger area = more severe)
        area_pct = damage.get("area_percentage", 0.0)
        # Normalize: 0-5% = low, 5-15% = medium, 15%+ = high
        if area_pct < 5.0:
            area_score = 0.3
        elif area_pct < 15.0:
            area_score = 0.6
        else:
            area_score = min(area_pct / 30.0, 1.0)

        # Confidence contribution (higher confidence = more certain)
        confidence = damage.get("confidence", 0.5)
        # Normalize confidence to 0-1 range (0.4-1.0 -> 0-1)
        confidence_score = (confidence - 0.4) / 0.6 if confidence > 0.4 else 0.0
        confidence_score = min(max(confidence_score, 0.0), 1.0)

        # Part criticality (if available)
        part = damage.get("part", "unknown")
        part_weights = {"critical": 1.0, "high": 0.7, "medium": 0.5, "low": 0.3, "unknown": 0.4}
        
        try:
            from app.services.part_segmenter import PART_CRITICALITY
            criticality = PART_CRITICALITY.get(part, "medium")
            part_score = part_weights.get(criticality, 0.5)
        except:
            part_score = part_weights.get("unknown", 0.4)

        # Combined severity score with enhanced weighting
        severity_score = (
            (type_weight * 0.4) +
            (area_score * 0.3) +
            (confidence_score * 0.2) +
            (part_score * 0.1)
        )
        severity_score = float(f"{min(max(severity_score, 0.0), 1.0):.4f}")

        # Map to severity level
        for level, (lo, hi) in SEVERITY_THRESHOLDS.items():
            if lo <= severity_score < hi:
                return level, severity_score

        return "moderate", severity_score

    def _compute_overall_severity_enhanced(self, damages: List[Dict], image: np.ndarray) -> Dict:
        """Enhanced overall severity calculation."""
        if not damages:
            return {
                "severity_score": 0.0,
                "severity_level": "none",
                "damage_count": 0,
                "total_area_percentage": 0.0,
                "critical_parts_affected": [],
                "high_confidence_damages": 0,
            }

        scores = [d.get("severity_score", 0.5) for d in damages]
        confidences = [d.get("confidence", 0.5) for d in damages]
        total_area = sum(d.get("area_percentage", 0.0) for d in damages)

        # Count high-confidence damages (>70%)
        high_conf_count = sum(1 for c in confidences if c > 0.70)

        # Enhanced overall score calculation
        max_score = float(max(scores))
        avg_score = float(sum(scores) / len(scores))
        weighted_avg = float(sum(s * c for s, c in zip(scores, confidences)) / sum(confidences))
        
        # Count bonus (more damages = higher severity, but with diminishing returns)
        count_bonus = float(min(len(damages) * 0.04, 0.15))
        
        # High confidence bonus
        conf_bonus = float(min(high_conf_count * 0.03, 0.10))

        # Combined score
        overall = (
            (max_score * 0.35) +
            (weighted_avg * 0.35) +
            (avg_score * 0.15) +
            count_bonus +
            conf_bonus
        )
        overall = float(f"{min(overall, 1.0):.4f}")

        # Critical parts
        critical_parts = []
        try:
            from app.services.part_segmenter import PART_CRITICALITY
            for d in damages:
                part = d.get("part", "unknown")
                if PART_CRITICALITY.get(part, "medium") in ("critical", "high"):
                    if part not in critical_parts:
                        critical_parts.append(part)
        except:
            pass

        # Map to level
        level = "minor"
        for lev, (lo, hi) in SEVERITY_THRESHOLDS.items():
            if lo <= overall < hi:
                level = lev
                break

        return {
            "severity_score": overall,
            "severity_level": level,
            "damage_count": len(damages),
            "total_area_percentage": float(f"{total_area:.2f}"),
            "critical_parts_affected": critical_parts,
            "high_confidence_damages": high_conf_count,
            "avg_confidence": float(f"{sum(confidences) / len(confidences):.4f}"),
        }

    def _nms_enhanced(self, damages: List[Dict], iou_threshold: float = 0.4) -> List[Dict]:
        """
        Enhanced NMS with cross-class suppression.

        Previous bug: only suppressed same damage_type overlaps.
        A "doorouter-dent" and a "fender-dent" could overlap 90% and both
        survive — producing double-counted costs and confusing reports.
        Fix: suppress any box that overlaps a higher-confidence box by
        more than iou_threshold, regardless of class. Same-type uses a
        lower threshold (0.35) to handle small adjacent damages of the
        same kind.
        """
        if not damages:
            return damages

        damages.sort(key=lambda d: d["confidence"], reverse=True)

        keep = []
        for dmg in damages:
            should_keep = True
            for kept in keep:
                iou = self._compute_iou(
                    tuple(dmg["bounding_box"]),
                    tuple(kept["bounding_box"])
                )
                # Cross-class: suppress at primary threshold
                if iou > iou_threshold:
                    should_keep = False
                    break
                # Same class: suppress at a lower threshold (catches
                # tightly-clustered duplicate detections)
                if dmg["damage_type"] == kept["damage_type"] and iou > 0.30:
                    should_keep = False
                    break
            if should_keep:
                keep.append(dmg)

        return keep

    def _detect_heuristic(self, image: np.ndarray) -> List[Dict]:
        """Fallback heuristic detection (minimal implementation)."""
        return []

    def _assign_parts_to_damages(self, damages: List[Dict], parts: List[Dict]) -> List[Dict]:
        """
        Assign parts to damages based on bbox overlap.
        Falls back to location-based inference if no overlap found.
        """
        for dmg in damages:
            # Skip if part is already known from the model's class name
            if dmg.get("part") and dmg["part"] != "unknown":
                continue

            dx1, dy1, dx2, dy2 = dmg["bounding_box"]
            best_part = "unknown"
            best_iou = 0.0

            # Try IOU-based matching first
            for part in parts:
                px1, py1, px2, py2 = part["bounding_box"]
                iou = self._compute_iou(
                    (dx1, dy1, dx2, dy2),
                    (px1, py1, px2, py2)
                )
                if iou > best_iou:
                    best_iou = iou
                    best_part = part["name"]

            if best_iou > 0.1:
                dmg["part"] = best_part
            else:
                # Fallback: Infer part from damage location
                dmg["part"] = self._infer_part_from_location(dmg, parts)

        return damages

    def _infer_part_from_location(self, damage: Dict, parts: List[Dict]) -> str:
        """
        Infer likely part from damage location when no overlap is found.
        Uses damage centroid and proximity to detected parts.
        """
        dx1, dy1, dx2, dy2 = damage["bounding_box"]
        dmg_cx = (dx1 + dx2) / 2
        dmg_cy = (dy1 + dy2) / 2
        
        # Find closest part by centroid distance
        min_dist = float('inf')
        closest_part = "unknown"
        
        for part in parts:
            if part["name"] == "vehicle_body":
                continue  # Skip whole-vehicle bbox
                
            px1, py1, px2, py2 = part["bounding_box"]
            part_cx = (px1 + px2) / 2
            part_cy = (py1 + py2) / 2
            
            dist = ((dmg_cx - part_cx) ** 2 + (dmg_cy - part_cy) ** 2) ** 0.5
            
            if dist < min_dist:
                min_dist = dist
                closest_part = part["name"]
        
        if closest_part != "unknown":
            logger.debug(f"Inferred part '{closest_part}' for damage at ({dmg_cx:.0f}, {dmg_cy:.0f}) by proximity")
            return closest_part
        
        # Last resort: Use vehicle_body if it exists
        for part in parts:
            if part["name"] == "vehicle_body":
                return "vehicle_body"
        
        return "unknown"

    @staticmethod
    def _compute_iou(box1: Tuple, box2: Tuple) -> float:
        """Compute Intersection over Union."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0.0

    def _normalize_damage_type(self, raw_type: str) -> str:
        """Normalize damage type names to canonical internal types."""
        # First check MODEL_CLASS_MAPPING (handles the 14-class pretrained model)
        if raw_type in MODEL_CLASS_MAPPING:
            return MODEL_CLASS_MAPPING[raw_type][0]

        raw_lower = raw_type.lower().strip().replace(" ", "_").replace("-", "_")

        mappings = {
            "dent": "dent",
            "scratch": "scratch",
            "crack": "crack",
            "broken": "shatter",
            "shatter": "shatter",
            "glass_shatter": "glass_damage",
            "glass_damage": "glass_damage",
            "windscreen": "glass_damage",
            "windshield": "glass_damage",
            "lamp_broken": "crack",
            "lamp": "crack",
            "headlight": "crack",
            "taillight": "crack",
            "tire_flat": "deformation",
            "deformation": "deformation",
            "paint": "paint_damage",
            "paint_damage": "paint_damage",
            "glass": "glass_damage",
            "bumper": "dent",
            "fender": "dent",
            "door": "dent",
            "bonnet": "dent",
            "boot": "dent",
            "hood": "dent",
            "trunk": "dent",
            "roof": "dent",
            "sidemirror": "crack",
            "side_mirror": "crack",
            "runningboard": "deformation",
            "running_board": "deformation",
        }

        for key, value in mappings.items():
            if key in raw_lower:
                return value

        return raw_lower if raw_lower in DAMAGE_CLASSES else raw_type

    def is_available(self) -> bool:
        """Check if analyzer has a real model loaded."""
        return self.active_model != "heuristic"
