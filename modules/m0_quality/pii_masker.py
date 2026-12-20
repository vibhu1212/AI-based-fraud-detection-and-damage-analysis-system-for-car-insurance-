"""
PII Masker - Damage-aware two-stage ML pipeline with OCR validation.

APPROACH:
  Stage 0: Detect damage regions (preserve for insurance assessment)
  Stage 1: YOLO11 detects potential face/plate regions
  Stage 2: PaddleOCR validates license plates contain actual text
  Stage 3: Check overlap with damage regions
  Stage 4: Blur only PII that doesn't overlap with damage

MODELS:
  - Damage Detection: YOLO11 (M4 integration)
  - Face Detection: YOLO11n (trust completely, no validation needed)
  - Plate Detection: YOLO11m → PaddleOCR validation
  - OCR: PaddleOCR (optimized for license plate text recognition)

DAMAGE PRESERVATION:
  - If PII overlaps with damage (IoU > 0.3), use selective masking
  - Preserve damage areas for insurance assessment
  - Only blur PII in non-damage regions

VALIDATION:
  - Indian plates: XX 00 XX 0000 (excludes I, O to avoid confusion with 1, 0)
  - Bharat series: 00 BH 0000 XX
  - Only blur plates that pass OCR + regex validation
"""
import cv2
import numpy as np
import base64
import logging
import re
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch.utils.data.dataloader')

# 🛡️ Sentinel: Removed insecure torch.load monkey-patch to enforce weights_only=True (CWE-502)
try:
    import torch
except Exception:
    pass

logger = logging.getLogger(__name__)

# Configuration
BLUR_KERNEL = (99, 99)
# The project keeps runtime weights under backend/models. Resolve from this
# module's repository root so local and API imports use the same assets.
REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "backend" / "models"

# Confidence thresholds (low for YOLO, rely on OCR validation)
FACE_CONFIDENCE = 0.20
# Raised from 0.01 → 0.08: at 0.01 the model floods output with reflections, stickers,
# and badges. OCR cannot reliably filter these because it returns text for almost anything.
# 0.08 still catches real plates (which score 0.15–0.99) while dropping obvious noise.
PLATE_CONFIDENCE = 0.08
DAMAGE_CONFIDENCE = 0.25  # Damage detection threshold

# Image size for detection (larger size for small plates)
PLATE_IMGSZ = 1280  # Increased from default 640 to detect smaller plates

# NMS IoU threshold
NMS_IOU_THRESHOLD = 0.5

# Damage overlap threshold - if PII overlaps with damage by more than this, preserve damage
# Raised from 0.1 → 0.25: requires meaningful overlap before skipping PII.
# The previous 0.1 threshold caused plates to be skipped by heuristic damage zones.
DAMAGE_OVERLAP_THRESHOLD = 0.25

# Indian license plate regex patterns (excludes I, O per RTO rules)
INDIAN_PLATE_PATTERNS = [
    r'^[A-Z]{2}\s?[0-9]{1,2}\s?[A-HJ-NP-Z]{1,2}\s?[0-9]{4}$',  # Standard: DL 01 AA 1234
    r'^[0-9]{2}\s?BH\s?[0-9]{4}\s?[A-HJ-NP-Z]{1,2}$',  # Bharat: 22 BH 1234 AB
]

# Model cache
_face_model = None
_plate_model = None
_damage_model = None
_ocr_reader = None


def _load_face_model():
    """Load YOLO11n face detection model."""
    global _face_model
    if _face_model is None:
        try:
            from ultralytics import YOLO
            model_path = MODELS_DIR / "yolo11n_face.pt"

            if not model_path.exists():
                logger.info("[M0] Face detection model not found - PII masking will skip face detection")
                logger.info("[M0] To enable face detection, download model to: models/yolo11n_face.pt")
                _face_model = False
                return None

            _face_model = YOLO(str(model_path))
            logger.info("✓ Face detection model loaded")
        except Exception as e:
            logger.warning(f"Failed to load face model: {e}")
            _face_model = False

    return _face_model if _face_model is not False else None


def _load_plate_model():
    """Load YOLO11m license plate detection model."""
    global _plate_model
    if _plate_model is None:
        try:
            from ultralytics import YOLO

            for name in ["yolo11m_plates.pt", "yolo11x_plates.pt", "yolo11n_plates.pt"]:
                model_path = MODELS_DIR / name
                if model_path.exists():
                    _plate_model = YOLO(str(model_path))
                    logger.info(f"✓ Plate detection model loaded: {name}")
                    return _plate_model

            logger.info("[M0] License plate detection model not found - PII masking will skip plate detection")
            logger.info("[M0] To enable plate detection, download model to: models/yolo11m_plates.pt")
            _plate_model = False
        except Exception as e:
            logger.warning(f"Failed to load plate model: {e}")
            _plate_model = False

    return _plate_model if _plate_model is not False else None


def _load_damage_model():
    """Load YOLO11 damage detection model (M4)."""
    global _damage_model
    if _damage_model is None:
        try:
            from ultralytics import YOLO

            # Try to find trained damage detection model
            for name in ["yolo11m_damage_reverend.pt", "yolo11m_damage.pt", "yolo11x_damage.pt", "yolo11n_damage.pt"]:
                model_path = MODELS_DIR / name
                if model_path.exists():
                    _damage_model = YOLO(str(model_path))
                    logger.info(f"✓ Damage detection model loaded for PII masking: {name}")
                    return _damage_model

            # Check in runs directory (training output)
            runs_dir = REPO_ROOT / "backend" / "runs" / "detect"
            if runs_dir.exists():
                for run_dir in sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    if run_dir.is_dir():
                        weights_dir = run_dir / "weights"
                        if weights_dir.exists():
                            best_path = weights_dir / "best.pt"
                            if best_path.exists():
                                _damage_model = YOLO(str(best_path))
                                logger.info(f"✓ Damage detection model loaded from: {best_path}")
                                return _damage_model

            logger.info("[M0] Damage detection model not found - PII masking will work without damage awareness")
            logger.info("[M0] This is normal - damage-aware PII masking is optional")
            _damage_model = False
        except Exception as e:
            logger.debug(f"Damage model loading skipped: {e}")
            _damage_model = False

    return _damage_model if _damage_model is not False else None


def _load_ocr_reader():
    """Load PaddleOCR reader for license plate validation."""
    global _ocr_reader
    if _ocr_reader is None:
        import os
        os.environ["HOME"] = "/tmp"
        os.environ["PADDLE_HOME"] = "/tmp/.paddleocr"
        os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            try:
                from paddleocr import PaddleOCR  # type: ignore
                _ocr_reader = PaddleOCR(
                    use_angle_cls=True,
                    lang='en',
                    show_log=False
                )
                logger.info("✓ PaddleOCR reader loaded")
            except Exception as e:
                logger.warning(f"PaddleOCR failed to load: {e} — plate validation will trust character contour & YOLO structure")
                _ocr_reader = False

    return _ocr_reader if _ocr_reader is not False else None


def _calculate_iou(box1: Tuple, box2: Tuple) -> float:
    """
    Calculate Intersection over Union between two boxes.
    Boxes can be in (x, y, w, h) or (x1, y1, x2, y2) format.
    """
    # Convert to (x1, y1, x2, y2) format
    if len(box1) == 4:
        x1_1, y1_1, w1, h1 = box1
        x2_1, y2_1 = x1_1 + w1, y1_1 + h1
    else:
        x1_1, y1_1, x2_1, y2_1 = box1

    if len(box2) == 4:
        x1_2, y1_2, w2, h2 = box2
        x2_2, y2_2 = x1_2 + w2, y1_2 + h2
    else:
        x1_2, y1_2, x2_2, y2_2 = box2

    # Calculate intersection
    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection = (x_right - x_left) * (y_bottom - y_top)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def detect_damage_regions(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Detect damage regions in the image using YOLO11 damage detection model.
    Falls back to heuristic detection if model not available.

    Returns:
        List of damage bounding boxes in (x, y, w, h) format
    """
    damage_model = _load_damage_model()

    # Try ML model first
    if damage_model is not None:
        try:
            results = damage_model(image, verbose=False, conf=DAMAGE_CONFIDENCE)

            damage_boxes = []
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                conf = float(box.conf[0])

                damage_boxes.append((x1, y1, w, h))
                logger.debug(f"Damage detected (ML): bbox=({x1},{y1},{w},{h}), conf={conf:.3f}")

            logger.info(f"Detected {len(damage_boxes)} damage region(s) using ML model")
            return damage_boxes

        except Exception as e:
            logger.error(f"Damage detection error: {e}")

    # No ML model available — return EMPTY list.
    # IMPORTANT: Do NOT use a heuristic "front 70%" box as a damage zone.
    # A box covering most of the image caused license plates (which sit in
    # the plate-detection hotspot) to be incorrectly skipped by the damage-
    # overlap check, leaving real plates unblurred in the output (privacy leak).
    # When there is no ML damage model we cannot know where damage is, so
    # we conservatively skip damage-awareness entirely and blur ALL PII.
    logger.info("[M0] No damage model available — skipping heuristic zones, all PII will be masked")
    return []


def check_damage_overlap(pii_box: Tuple[int, int, int, int], damage_boxes: List[Tuple[int, int, int, int]]) -> bool:
    """
    Check if PII box overlaps significantly with any damage region.
    Uses Intersection over Area of the PII box (IoA) rather than IoU,
    so that if a small PII box is enclosed by a massive damage region,
    the overlap is recognized.

    Args:
        pii_box: PII bounding box (x, y, w, h)
        damage_boxes: List of damage bounding boxes

    Returns:
        True if PII overlaps with damage (should preserve damage), False otherwise
    """
    if not damage_boxes:
        return False

    px, py, pw, ph = pii_box
    px2, py2 = px + pw, py + ph
    pii_area = pw * ph

    if pii_area <= 0:
        return False

    for dx, dy, dw, dh in damage_boxes:
        dx2, dy2 = dx + dw, dy + dh

        # Calculate intersection
        x_left = max(px, dx)
        y_top = max(py, dy)
        x_right = min(px2, dx2)
        y_bottom = min(py2, dy2)

        if x_right > x_left and y_bottom > y_top:
            intersection = (x_right - x_left) * (y_bottom - y_top)
            ioa = intersection / pii_area

            if ioa > DAMAGE_OVERLAP_THRESHOLD:
                logger.info(f"PII overlaps with damage (IoA={ioa:.3f}), preserving damage area")
                return True

    return False


def _apply_nms(boxes: List[Tuple], confidences: List[float], iou_threshold: float = 0.5) -> List[int]:
    """
    Apply Non-Maximum Suppression to remove duplicate detections.
    Returns indices of boxes to keep.
    """
    if len(boxes) == 0:
        return []

    # Sort by confidence (highest first)
    indices = sorted(range(len(confidences)), key=lambda i: confidences[i], reverse=True)
    keep = []

    while indices:
        current = indices[0]
        keep.append(current)
        indices = indices[1:]

        # Remove boxes with high IoU with current box
        remaining = []
        for idx in indices:
            iou = _calculate_iou(boxes[current], boxes[idx])
            if iou < iou_threshold:
                remaining.append(idx)
            else:
                logger.debug(f"NMS: Removing duplicate (IoU={iou:.2f})")

        indices = remaining

    return keep


def _blur_region(image: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Apply Gaussian blur to a region."""
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image.shape[1], x + w)
    y2 = min(image.shape[0], y + h)

    if x2 <= x1 or y2 <= y1:
        return image

    roi = image[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(roi, BLUR_KERNEL, 0)
    image[y1:y2, x1:x2] = blurred

    return image


def _has_text_structure(crop: np.ndarray) -> bool:
    """Check if image crop contains character-like contour structure."""
    if crop is None or crop.size == 0:
        return False
    h, w = crop.shape[:2]
    if h < 10 or w < 20:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    char_count = 0
    for c in contours:
        cx, cy, cw, ch = cv2.boundingRect(c)
        if 0.15 * h <= ch <= 0.85 * h and 0.05 * w <= cw <= 0.45 * w:
            aspect = cw / float(ch)
            if 0.12 <= aspect <= 1.3:
                char_count += 1
    return char_count >= 3


def _validate_plate_with_ocr(
    image: np.ndarray, x: int, y: int, w: int, h: int, conf: float = 0.0
) -> bool:
    """
    Validate if a detected region is an actual license plate.
    """
    # ── Gate 1: Geometry ─────────────────────────────────────────────
    if w < 40 or h < 15:
        logger.debug(f"Plate rejected (too small): {w}×{h}")
        return False

    aspect = w / max(h, 1)
    if aspect < 0.8 or aspect > 10.0:
        logger.debug(f"Plate rejected (bad aspect {aspect:.2f}): {w}×{h}")
        return False

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image.shape[1], x + w)
    y2 = min(image.shape[0], y + h)

    if x2 <= x1 or y2 <= y1:
        return False

    plate_crop = image[y1:y2, x1:x2]

    # Gate 1.5: Character Structure Verification (Reject plain wall/door shapes)
    if not _has_text_structure(plate_crop):
        logger.debug(f"Plate rejected (no character structure): ({x},{y},{w},{h})")
        return False

    # ── Gate 2: OCR ──────────────────────────────────────────────────
    ocr_reader = _load_ocr_reader()
    if ocr_reader is None:
        if conf >= 0.20:
            logger.debug(f"No OCR, trusting YOLO + character structure (conf={conf:.2f})")
            return True
        return False

    try:
        # Enhanced preprocessing for better OCR accuracy on plates:
        # 1. Upscale to give OCR enough pixel density
        ph, pw = plate_crop.shape[:2]
        target_w = max(200, int(pw * 2.5))  # At least 200px wide
        scale = target_w / pw
        plate_crop = cv2.resize(
            plate_crop,
            (target_w, int(ph * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

        # 2. Convert to grayscale for preprocessing analysis
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

        # 3. Adaptive contrast enhancement — plates often have low contrast
        #    due to lighting, dirt, or angle
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # 4. Mild denoising to reduce artifacts from upscaling
        denoised = cv2.fastNlMeansDenoising(enhanced, h=8, templateWindowSize=7, searchWindowSize=21)

        # 5. Try OCR on the enhanced grayscale image (PaddleOCR works better
        #    on clean grayscale than on noisy color crops)
        result = ocr_reader.ocr(denoised, cls=True)
        logger.debug(f"PaddleOCR raw (grayscale): {result}")

        ocr_results = []
        if result and result[0]:
            for line in result[0]:
                if line and len(line) >= 2:
                    t = line[1][0] if isinstance(line[1], tuple) else line[1]
                    ocr_results.append(str(t))

        # If grayscale didn't yield results, try on the original color crop
        if not ocr_results:
            result = ocr_reader.ocr(plate_crop, cls=True)
            logger.debug(f"PaddleOCR raw (color): {result}")
            if result and result[0]:
                for line in result[0]:
                    if line and len(line) >= 2:
                        t = line[1][0] if isinstance(line[1], tuple) else line[1]
                        ocr_results.append(str(t))

        # ── Gate 3: Pattern / confidence ─────────────────────────────
        if not ocr_results:
            # No text extracted from this region.
            # Trust YOLO if detection confidence is >= 0.15 (typical for real license plates)
            if conf >= 0.15:
                logger.info(f"No OCR text, trusting YOLO plate model (conf={conf:.2f}): ({x},{y},{w},{h})")
                return True
            logger.debug(f"No OCR text + low conf ({conf:.2f}), rejecting: ({x},{y},{w},{h})")
            return False

        # Normalise combined text
        raw_text = ' '.join(ocr_results) if ocr_results else ''
        text = raw_text.upper()
        text_clean = (
            text.replace(' ', '').replace('-', '').replace('_', '')
                .replace('O', '0').replace('I', '1').replace('|', '1')
        )

        alnum = "".join(c for c in text_clean if c.isalnum()) if text_clean else ""
        digits = sum(1 for c in alnum if c.isdigit()) if alnum else 0
        density = digits / len(alnum) if alnum else 0.0

        logger.debug(f"OCR text: '{raw_text}' → normalised: '{text_clean}' (alnum='{alnum}', density={density:.2f}) [{x},{y},{w},{h}]")

        # High confidence override: if YOLO plate model confidence is >= 0.18, trust it
        # UNLESS the OCR text is clearly a long sign/banner (density < 0.05 or length > 25)
        if conf >= 0.18:
            if alnum and (len(alnum) > 25 or density < 0.05):
                logger.debug(f"YOLO override rejected: conf={conf:.2f} but text is clearly a sign: '{alnum}'")
                return False
            logger.info(f"✓ YOLO plate model trusted (conf={conf:.2f}): ({x},{y},{w},{h})")
            return True

        if not ocr_results:
            # No text extracted from this region and conf is not extremely high
            if conf >= 0.30:
                logger.debug(f"No OCR text, trusting YOLO (conf={conf:.2f}): ({x},{y},{w},{h})")
                return True
            logger.debug(f"No OCR text + low conf ({conf:.2f}), rejecting: ({x},{y},{w},{h})")
            return False

        # Try strict Indian plate regex first (highest confidence)
        for pattern in INDIAN_PLATE_PATTERNS:
            if re.match(pattern, text_clean):
                logger.info(f"✓ Plate validated (regex): '{text_clean}'")
                return True

        # Partial match: at least 4 alphanumeric chars (RTO starts, e.g. UK17)
        # Must contain letters and digits, and digit density must be >= 25% (prevents WAGONR / logos)
        if len(alnum) >= 4 and re.search(r'[A-Z]', alnum) and re.search(r'[0-9]', alnum):
            if density >= 0.25 and len(alnum) <= 20:
                logger.info(f"✓ Plate validated (partial): '{alnum}' (density={density:.2f})")
                return True
            else:
                logger.debug(f"Plate rejected (bad density {density:.2f} or length {len(alnum)}): '{alnum}'")

        # Short or non-alphanumeric text — reject
        logger.debug(f"Plate rejected (text not plate-like): '{text_clean}'")
        return False

    except Exception as e:
        logger.error(f"OCR validation error: {e}")
        # On hard errors, fall back to confidence-gated trust
        return conf >= 0.20


def detect_and_blur_faces(image: np.ndarray, damage_boxes: List[Tuple] = None) -> Tuple[np.ndarray, List[Tuple], int, int, List[Dict]]:
    """
    Detect and blur faces with NMS deduplication and damage awareness.

    Args:
        image: Input image
        damage_boxes: List of damage bounding boxes to avoid

    Returns:
        (image, faces_found, faces_blurred, faces_skipped, faces_details)
    """
    face_model = _load_face_model()
    if face_model is None:
        return image, [], 0, 0, []

    if damage_boxes is None:
        damage_boxes = []

    h_img, w_img = image.shape[:2]

    try:
        results = face_model(image, verbose=False, conf=FACE_CONFIDENCE)

        # Collect all detections
        boxes = []
        confidences = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bw, bh = x2 - x1, y2 - y1
            conf = float(box.conf[0])

            # Filter out abnormally large face detections with low confidence (likely false positives)
            face_area = bw * bh
            img_area = w_img * h_img
            if face_area > 0.04 * img_area and conf < 0.50:
                logger.warning(f"Face box rejected as likely false positive (too large & low confidence): {bw}x{bh}, conf={conf:.2f}")
                continue

            boxes.append((x1, y1, bw, bh))
            confidences.append(conf)

        # Apply NMS to remove duplicates
        keep_indices = _apply_nms(boxes, confidences, NMS_IOU_THRESHOLD)

        logger.info(f"Face detection: {len(boxes)} raw → {len(keep_indices)} after NMS")

        # Blur kept detections (skip if overlaps with damage)
        faces_found = []
        faces_blurred = 0
        faces_skipped = 0
        faces_details = []

        for idx in keep_indices:
            x1, y1, bw, bh = boxes[idx]
            conf = confidences[idx]

            # Add padding
            pad = int(min(bw, bh) * 0.15)
            fx = max(0, x1 - pad)
            fy = max(0, y1 - pad)
            fw = min(w_img - fx, bw + 2 * pad)
            fh = min(h_img - fy, bh + 2 * pad)

            face_box = (fx, fy, fw, fh)
            faces_found.append(face_box)

            # Check if face overlaps with damage
            if check_damage_overlap(face_box, damage_boxes):
                logger.info(f"Face skipped (overlaps damage): conf={conf:.3f}, bbox=({fx},{fy},{fw},{fh})")
                faces_skipped += 1
                faces_details.append({
                    "box": [fx, fy, fw, fh],
                    "confidence": conf,
                    "status": "skipped",
                    "reason": "damage_overlay"
                })
                continue

            image = _blur_region(image, fx, fy, fw, fh)
            faces_blurred += 1
            faces_details.append({
                "box": [fx, fy, fw, fh],
                "confidence": conf,
                "status": "blurred",
                "reason": "success"
            })
            logger.info(f"Face blurred: conf={conf:.3f}, bbox=({fx},{fy},{fw},{fh})")

    except Exception as e:
        logger.error(f"Face detection error: {e}")
        return image, [], 0, 0, []

    return image, faces_found, faces_blurred, faces_skipped, faces_details


def detect_and_blur_plates(image: np.ndarray, damage_boxes: List[Tuple] = None, original_image: np.ndarray = None) -> Tuple[np.ndarray, List[Tuple], int, int, List[Dict]]:
    """
    Two-stage license plate detection with OCR validation and damage awareness.

    Stage 1: YOLO11 detects potential plate regions (low confidence)
    Stage 2: OCR validates each region contains actual plate text
    Stage 3: Check overlap with damage regions
    Stage 4: Blur only validated plates that don't overlap with damage

    This eliminates false positives (car logos, badges, reflections) and preserves damage areas.

    Args:
        image: Input image
        damage_boxes: List of damage bounding boxes to avoid
        original_image: Optional unblurred original image to use for detection and OCR (prevents face blur artifacts)

    Returns:
        (image, plates_found, plates_blurred, plates_skipped, plates_details)
    """
    plate_model = _load_plate_model()
    if plate_model is None:
        return image, [], 0, 0, []

    if damage_boxes is None:
        damage_boxes = []

    if original_image is None:
        original_image = image.copy()

    h_img, w_img = image.shape[:2]

    try:
        # Multi-scale detection: run at both 640 and 1280 to catch large and small plates
        # At 1280 the model excels at small distant plates; at 640 it catches large close plates
        all_boxes = []
        all_confidences = []

        for det_imgsz in [640, 1280]:
            results = plate_model(original_image, verbose=False, conf=PLATE_CONFIDENCE, imgsz=det_imgsz)

            logger.info(f"Plate detection config: imgsz={det_imgsz}, conf={PLATE_CONFIDENCE}")

            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bw, bh = x2 - x1, y2 - y1
                conf = float(box.conf[0])

                logger.debug(f"Raw detection (imgsz={det_imgsz}): bbox=({x1},{y1},{x2},{y2}), conf={conf:.3f}")

                all_boxes.append((x1, y1, bw, bh))
                all_confidences.append(conf)

        # Apply NMS to remove duplicates across scales
        keep_indices = _apply_nms(all_boxes, all_confidences, NMS_IOU_THRESHOLD)

        logger.info(f"Plate detection: {len(all_boxes)} raw → {len(keep_indices)} after NMS")

        # OCR validation + damage check + blur
        plates_found = []
        validated = 0
        rejected = 0
        plates_blurred = 0
        plates_skipped = 0
        plates_details = []

        for idx in keep_indices:
            x1, y1, bw, bh = all_boxes[idx]
            conf = all_confidences[idx]

            # Stage 2: OCR validation (now passes conf for confidence-gated trust)
            is_valid = _validate_plate_with_ocr(original_image, x1, y1, bw, bh, conf=conf)

            # Add padding
            pad_x = int(bw * 0.10)
            pad_y = int(bh * 0.20)
            px = max(0, x1 - pad_x)
            py = max(0, y1 - pad_y)
            pw = min(w_img - px, bw + 2 * pad_x)
            ph = min(h_img - py, bh + 2 * pad_y)
            plate_box = (px, py, pw, ph)

            if not is_valid:
                logger.debug(f"Rejected: conf={conf:.3f}, bbox=({x1},{y1},{bw},{bh}) - validation failed")
                rejected += 1
                plates_details.append({
                    "box": [px, py, pw, ph],
                    "confidence": conf,
                    "status": "rejected",
                    "reason": "ocr_validation_failed"
                })
                continue

            validated += 1
            plates_found.append(plate_box)

            # Stage 3: Check if plate overlaps with damage
            if check_damage_overlap(plate_box, damage_boxes):
                logger.info(f"Plate skipped (overlaps damage): conf={conf:.3f}, bbox=({px},{py},{pw},{ph})")
                plates_skipped += 1
                plates_details.append({
                    "box": [px, py, pw, ph],
                    "confidence": conf,
                    "status": "skipped",
                    "reason": "damage_overlay"
                })
                continue

            # Stage 4: Blur only if no damage overlap
            image = _blur_region(image, px, py, pw, ph)
            plates_blurred += 1
            plates_details.append({
                "box": [px, py, pw, ph],
                "confidence": conf,
                "status": "blurred",
                "reason": "success"
            })
            logger.info(f"✓ Plate blurred: conf={conf:.3f}, bbox=({px},{py},{pw},{ph})")

        logger.info(f"OCR validation: {validated} valid, {rejected} rejected")
        logger.info(f"Damage awareness: {plates_blurred} blurred, {plates_skipped} skipped (overlap)")

        # Fallback for tilted/rotated images: if no validated plates were blurred in the standard orientation
        if plates_blurred == 0:
            center = (w_img // 2, h_img // 2)
            for angle in [-30, 30]:
                logger.info(f"Tilted plate fallback: running plate search at {angle} degrees...")
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(original_image, M, (w_img, h_img))

                rotated_results = plate_model(rotated, verbose=False, conf=PLATE_CONFIDENCE, imgsz=PLATE_IMGSZ)

                if len(rotated_results[0].boxes) == 0:
                    continue

                fallback_boxes = []
                fallback_confidences = []
                for box in rotated_results[0].boxes:
                    rx1, ry1, rx2, ry2 = map(int, box.xyxy[0])
                    rbw, rbh = rx2 - rx1, ry2 - ry1
                    rconf = float(box.conf[0])
                    fallback_boxes.append((rx1, ry1, rbw, rbh))
                    fallback_confidences.append(rconf)

                fallback_keep = _apply_nms(fallback_boxes, fallback_confidences, NMS_IOU_THRESHOLD)

                for f_idx in fallback_keep:
                    rx1, ry1, rbw, rbh = fallback_boxes[f_idx]
                    rconf = fallback_confidences[f_idx]

                    # Validate with OCR on rotated crop
                    is_valid = _validate_plate_with_ocr(rotated, rx1, ry1, rbw, rbh, conf=rconf)

                    # Pad
                    pad_x = int(rbw * 0.10)
                    pad_y = int(rbh * 0.20)
                    rpx = max(0, rx1 - pad_x)
                    rpy = max(0, ry1 - pad_y)
                    rpw = min(w_img - rpx, rbw + 2 * pad_x)
                    rph = min(h_img - rpy, rbh + 2 * pad_y)

                    # Map corners back to original image
                    pts = np.array([
                        [rpx, rpy],
                        [rpx + rpw, rpy],
                        [rpx + rpw, rpy + rph],
                        [rpx, rpy + rph]
                    ], dtype=np.float32)

                    M_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
                    pts_orig = cv2.transform(pts.reshape(-1, 1, 2), M_inv).reshape(-1, 2)
                    pts_orig_int = pts_orig.astype(np.int32)

                    # Standard horizontal bbox for metadata representation
                    x_min = max(0, int(np.min(pts_orig[:, 0])))
                    y_min = max(0, int(np.min(pts_orig[:, 1])))
                    x_max = min(w_img, int(np.max(pts_orig[:, 0])))
                    y_max = min(h_img, int(np.max(pts_orig[:, 1])))
                    orig_bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

                    if not is_valid:
                        logger.debug(f"Tilted plate at angle {angle} rejected: conf={rconf:.3f}, bbox={orig_bbox}")
                        plates_details.append({
                            "box": list(orig_bbox),
                            "confidence": rconf,
                            "status": "rejected",
                            "reason": "ocr_validation_failed"
                        })
                        continue

                    plates_found.append(orig_bbox)

                    # Check overlap with damage boxes
                    if check_damage_overlap(orig_bbox, damage_boxes):
                        logger.info(f"Tilted plate skipped due to damage overlap: conf={rconf:.3f}, bbox={orig_bbox}")
                        plates_skipped += 1
                        plates_details.append({
                            "box": list(orig_bbox),
                            "confidence": rconf,
                            "status": "skipped",
                            "reason": "damage_overlay"
                        })
                        continue

                    # Mask-blur the polygon in the original image
                    mask = np.zeros((h_img, w_img), dtype=np.uint8)
                    cv2.fillPoly(mask, [pts_orig_int], 255)

                    blurred_img = cv2.GaussianBlur(image, BLUR_KERNEL, 0)
                    image = np.where(mask[:, :, None] == 255, blurred_img, image)
                    plates_blurred += 1

                    plates_details.append({
                        "box": list(orig_bbox),
                        "confidence": rconf,
                        "status": "blurred",
                        "reason": "success"
                    })
                    logger.info(f"✓ Tilted plate successfully blurred at angle {angle}: conf={rconf:.3f}, bbox={orig_bbox}")

                # If we successfully found and blurred/skipped any tilted plates, stop checking other angles
                if plates_blurred + plates_skipped > 0:
                    break

    except Exception as e:
        logger.error(f"Plate detection error: {e}")
        return image, [], 0, 0, []

    return image, plates_found, plates_blurred, plates_skipped, plates_details


def redact(image: np.ndarray, enable_damage_awareness: bool = True) -> Tuple[np.ndarray, Dict]:
    """
    Damage-aware PII redaction with OCR validation.

    Process:
      0. Damage detection: YOLO11 (conf=0.25) → Identify damage regions to preserve
      1. Face detection: YOLO11n (conf=0.20) → Check damage overlap → Blur if safe
      2. Plate detection: YOLO11m (conf=0.08) → PaddleOCR validation → Check damage overlap → Blur if safe

    This approach:
      - Preserves damage areas for insurance assessment (critical!)
      - Trusts YOLO for faces (high accuracy, no validation needed)
      - Uses OCR to validate plates (eliminates false positives on logos/badges)
      - NMS removes duplicates (IoU > 0.5)
      - No manual guards (aspect ratio, size constraints)
      - Skips PII that overlaps with damage (IoU > 0.3)

    Args:
        image: Input image (BGR format)
        enable_damage_awareness: If True, detect damage and preserve those areas

    Returns:
        (redacted_image, metadata)
    """
    if image is None or image.size == 0:
        logger.error("Invalid input image")
        return image, {
            "faces_detected": 0,
            "plates_detected": 0,
            "faces_blurred": 0,
            "plates_blurred": 0,
            "faces_skipped": 0,
            "plates_skipped": 0,
            "damage_regions": 0,
            "faces_boxes": [],
            "plates_boxes": [],
            "damage_boxes": [],
            "pii_found": False,
            "ocr_validated": False,
            "damage_aware": False,
            "error": "Invalid input"
        }

    result = image.copy()

    # Stage 0: Detect damage regions (if enabled)
    damage_boxes = []
    if enable_damage_awareness:
        damage_boxes = detect_damage_regions(result)
        logger.info(f"Damage awareness: {len(damage_boxes)} damage region(s) detected")

    # Stage 1: Face detection (trust YOLO, check damage overlap)
    result, faces_boxes, faces_blurred, faces_skipped, faces_details = detect_and_blur_faces(result, damage_boxes)

    # Stage 2: Plate detection with OCR validation and damage awareness
    # Pass original unblurred image to prevent face blurs from breaking OCR on plates!
    result, plates_boxes, plates_blurred, plates_skipped, plates_details = detect_and_blur_plates(result, damage_boxes, original_image=image)

    # Report the validation path accurately. PaddleOCR is optional at runtime,
    # and the plate validator has a detector/character-structure fallback when
    # OCR cannot be loaded; callers must not interpret that fallback as OCR.
    ocr_available = _load_ocr_reader() is not None
    metadata = {
        "faces_detected": len(faces_boxes),
        "plates_detected": len(plates_boxes),
        "faces_blurred": faces_blurred,
        "plates_blurred": plates_blurred,
        "faces_skipped": faces_skipped,
        "plates_skipped": plates_skipped,
        "damage_regions": len(damage_boxes),
        "faces_boxes": faces_boxes,
        "plates_boxes": plates_boxes,
        "damage_boxes": damage_boxes,
        "pii_found": len(faces_boxes) > 0 or len(plates_boxes) > 0,
        "ocr_validated": ocr_available,
        "plate_validation_mode": (
            "ocr_with_confidence_fallback" if ocr_available
            else "character_structure_and_detector_confidence"
        ),
        "damage_aware": enable_damage_awareness and len(damage_boxes) > 0,
        "faces_details": faces_details,
        "plates_details": plates_details,
    }

    logger.info(f"✓ PII redaction complete: {faces_blurred}/{len(faces_boxes)} faces, {plates_blurred}/{len(plates_boxes)} plates (OCR validated, damage-aware)")

    return result, metadata


def image_to_b64(image: np.ndarray, quality: int = 75, max_width: int = 640) -> str:
    """Encode image to base64 JPEG with compression for API responses."""
    if image is None or image.size == 0:
        return ""

    # Resize for API response to reduce payload size
    h, w = image.shape[:2]
    if w > max_width:
        scale = max_width / w
        image = cv2.resize(image, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)

    success, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        return ""

    return base64.b64encode(buffer.tobytes()).decode('utf-8')
