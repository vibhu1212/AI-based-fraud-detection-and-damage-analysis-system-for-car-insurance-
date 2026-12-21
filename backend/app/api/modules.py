"""
Module Testing API — routes image uploads to real backend services.
Endpoint: POST /api/modules/{module_id}/process
"""
import asyncio
import time
import tempfile
import logging
import base64
from datetime import date
from decimal import Decimal
import numpy as np
import cv2
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
from app.config import settings
from app.api.pipeline_api import (
    MAX_FILE_SIZE_BYTES,
    MAX_FILES_PER_REQUEST,
    SUPPORTED_IMAGE_TYPES,
    _validate_upload,
)

logger = logging.getLogger(__name__)


def _image_to_b64(img: np.ndarray, fmt: str = ".jpg", quality: int = 75, max_width: int = 640) -> str:
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(fmt, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")
router = APIRouter()

DEFERRED = {"status": "deferred", "message": "Module deferred to later phase (Fraud Detection / 3D Depth)"}

VALID_MODULES = {"M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"}
SAMPLE_DIR = Path(__file__).resolve().parents[3] / "datasets" / "QuickShare_2603162320"
MODULE_TEST_DEPENDENCIES = {
    "M3": ["M2"],
    "M4": ["M2", "M3"],
    "M5": ["M2", "M3", "M4"],
    "M6": ["M2", "M3", "M4", "M5"],
    "M7": ["M0", "M1", "M2", "M3", "M4", "M5", "M6"],
}


class M6QuoteLineInput(BaseModel):
    line_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=300)
    category: Literal["part", "labour", "paint", "fee", "other"]
    quantity: Decimal = Field(gt=0, le=100000)
    unit_price: Decimal = Field(gt=0, le=100000000)
    tax_rate_pct: Decimal = Field(default=Decimal("0"), ge=0, le=100)
    source_reference: str = Field(default="", max_length=1000)


class M6QuoteInput(BaseModel):
    quote_reference: str = Field(min_length=1, max_length=120)
    provider_name: str = Field(min_length=1, max_length=200)
    issued_on: date
    valid_until: Optional[date] = None
    currency: Literal["INR"] = "INR"
    vehicle_variant: str = Field(min_length=1, max_length=200)
    source_reference: str = Field(min_length=1, max_length=1000)
    lines: List[M6QuoteLineInput] = Field(min_length=1, max_length=500)


class M6QuoteRangeInput(BaseModel):
    quotes: List[M6QuoteInput] = Field(min_length=1, max_length=10)


def _require_development_endpoint() -> None:
    if not settings.DEBUG:
        raise HTTPException(status_code=404, detail="Module test endpoints are disabled outside development mode")


def _sanitize(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _read_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


@router.post("/modules/{module_id}/process")
async def process_module(
    module_id: str,
    files: List[UploadFile] = File(...),
    model_select: Optional[str] = Query(None, description="M3 model select ('surveyor', 'google', 'combined')")
):
    _require_development_endpoint()
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")
    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(status_code=413, detail=f"A request may contain at most {MAX_FILES_PER_REQUEST} images")

    results = []
    request_bytes = 0
    for file in files:
        if file.content_type not in SUPPORTED_IMAGE_TYPES:
            raise HTTPException(status_code=400, detail="All files must be JPEG or PNG images")

        data = await file.read(MAX_FILE_SIZE_BYTES + 1)
        request_bytes += len(data)
        if request_bytes > MAX_FILE_SIZE_BYTES * 4:
            raise HTTPException(status_code=413, detail="Combined image payload exceeds the 40 MB request limit")
        try:
            _validate_upload(data, file.content_type)
        except OverflowError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        logger.info("[%s] Processing upload %s (%s bytes)", module_id, len(results) + 1, len(data))
        start = time.time()

        try:
            output = await asyncio.to_thread(_dispatch, module_id, data, model_select)
        except Exception as e:
            logger.exception(f"[{module_id}] Failed: {e}")
            output = {"status": "error", "message": str(e)}

        elapsed_ms = round((time.time() - start) * 1000)
        results.append({
            "module_id": module_id,
            "filename": f"image_{len(results) + 1}",
            "processing_time_ms": elapsed_ms,
            "execution_scope": "module_plus_dependencies" if MODULE_TEST_DEPENDENCIES.get(module_id) else "module_only",
            "dependency_modules": MODULE_TEST_DEPENDENCIES.get(module_id, []),
            "output": _sanitize(output),
        })

    return results if len(results) > 1 else results[0]


@router.post("/modules/M6/quote")
async def calculate_m6_quote(payload: M6QuoteRangeInput):
    """Compare one or more current workshop/OEM quotes for matching scope."""
    _require_development_endpoint()
    from app.services.repair_quote import QuoteValidationError, calculate_repair_quote_range

    try:
        return await asyncio.to_thread(
            calculate_repair_quote_range,
            [quote.model_dump(mode="json") for quote in payload.quotes],
        )
    except QuoteValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/modules/{module_id}/samples")
async def get_samples(module_id: str):
    _require_development_endpoint()
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")

    sample_dir = SAMPLE_DIR
    if not sample_dir.exists():
        return []

    samples = sorted([
        f.name for f in sample_dir.iterdir()
        if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ])
    return samples


@router.get("/modules/{module_id}/samples/{sample_name}")
async def get_sample_file(module_id: str, sample_name: str):
    _require_development_endpoint()
    from fastapi.responses import FileResponse
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")

    sample_dir = SAMPLE_DIR.resolve()
    sample_path = (sample_dir / sample_name).resolve()

    if not sample_path.is_relative_to(sample_dir):
        raise HTTPException(status_code=400, detail="Invalid sample name: Path traversal detected")

    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")

    return FileResponse(sample_path)



@router.post("/modules/{module_id}/process_sample")
async def process_sample(
    module_id: str,
    sample_name: str = Query(..., description="Name of sample image to process"),
    model_select: Optional[str] = Query(None, description="M3 model select ('surveyor', 'google', 'combined')")
):
    _require_development_endpoint()
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")

    sample_dir = SAMPLE_DIR.resolve()
    sample_path = (sample_dir / sample_name).resolve()

    if not sample_path.is_relative_to(sample_dir):
        raise HTTPException(status_code=400, detail="Invalid sample name: Path traversal detected")

    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample image not found: {sample_name}")

    with open(sample_path, "rb") as f:
        data = f.read()

    logger.info("[%s] Processing a bundled sample (%s bytes)", module_id, len(data))
    start = time.time()

    try:
        output = await asyncio.to_thread(_dispatch, module_id, data, model_select)
    except Exception as e:
        logger.exception(f"[{module_id}] Failed to process sample: {e}")
        output = {"status": "error", "message": str(e)}

    elapsed_ms = round((time.time() - start) * 1000)
    return {
        "module_id": module_id,
        "filename": "bundled_sample",
        "processing_time_ms": elapsed_ms,
        "execution_scope": "module_plus_dependencies" if MODULE_TEST_DEPENDENCIES.get(module_id) else "module_only",
        "dependency_modules": MODULE_TEST_DEPENDENCIES.get(module_id, []),
        "output": _sanitize(output),
    }



def _dispatch(module_id: str, data: bytes, model_select: Optional[str] = None) -> dict:
    if module_id == "M0":
        return _run_m0(data)
    elif module_id == "M2":
        return _run_m2(data)
    elif module_id == "M3":
        return _run_dependency_module("M3", data, model_select)
    elif module_id == "M4":
        return _run_dependency_module("M4", data, model_select)
    elif module_id == "M5":
        return _run_dependency_module("M5", data, model_select)
    elif module_id == "M6":
        return _run_m6(data)
    elif module_id == "M7":
        return _run_m7(data)
    elif module_id == "M1":
        return _run_m1(data)
    else:
        return DEFERRED


def _run_dependency_module(module_id: str, data: bytes, model_select: Optional[str] = None) -> dict:
    """Run a module through the shared pipeline context with its prerequisites."""
    from app.pipeline.orchestrator import PipelineOrchestrator

    image = _read_image(data)
    analysis = PipelineOrchestrator().run(
        image,
        image_bytes=data,
        modules=[module_id],
        config={"m3_model": model_select},
    )
    common = {
        "module_id": module_id,
        "upstream_modules_executed": analysis.get("modules_executed", []),
        "upstream_modules_skipped": analysis.get("modules_skipped", []),
        "upstream_modules_failed": analysis.get("modules_failed", []),
        "upstream_errors": analysis.get("errors", []),
    }
    if module_id == "M3":
        parts = analysis.get("parts", [])
        executed = "M3" in analysis.get("modules_executed", [])
        return {
            **common,
            "status": "success" if executed else "skipped",
            "reason": "" if executed else "Vehicle classification did not permit car-part analysis.",
            "parts": parts,
            "total_parts_detected": len(parts),
            "vehicle_id": analysis.get("vehicle_id"),
        }
    if module_id == "M4":
        executed = "M4" in analysis.get("modules_executed", [])
        damages = analysis.get("damages", [])
        return {
            **common,
            "status": "success" if executed else "skipped",
            "reason": "" if executed else "Vehicle classification did not permit car-damage analysis.",
            "damages": damages,
            "total_damages": len(damages),
            "severity": analysis.get("severity", {}),
            "parts": analysis.get("parts", []),
            "vehicle_id": analysis.get("vehicle_id"),
        }
    if module_id == "M5":
        depth = analysis.get("depth_estimation") or {}
        return {
            **depth,
            **common,
            "vehicle_info": analysis.get("vehicle_id", {}),
            "damages_used": len(analysis.get("damages", [])),
            "damages": analysis.get("damages", []),
            "parts": analysis.get("parts", []),
        }
    raise ValueError(f"Unsupported dependency module: {module_id}")


def _run_m0(data: bytes) -> dict:
    from app.services.quality_gate_enhanced import EnhancedQualityGateValidator
    from app.services.pii_masker import redact, image_to_b64

    img = _read_image(data)
    validator = EnhancedQualityGateValidator()
    quality = validator.validate_photo(img)
    quality["status"] = "passed" if quality.get("passed") else "failed"

    redacted_img, pii_meta = redact(img)

    return {
        **quality,
        **pii_meta,
        "redacted_image_b64": image_to_b64(redacted_img),
    }


def _run_m1(data: bytes) -> dict:
    """M1 — Fraud Detection (Deepfake/Tamper + EXIF)"""
    from app.services.fraud_detector import FraudDetector

    img = _read_image(data)
    detector = FraudDetector()
    result = detector.analyze(img, data)
    result["status"] = "success"
    return result


def _run_m2(data: bytes) -> dict:
    from app.services.vehicle_classifier import VehicleClassifier
    # Write to temp file — YOLO needs a file path
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        classifier = VehicleClassifier()
        result = classifier.classify(tmp_path)
        if result is None:
            return {"status": "model_not_found", "message": "Vehicle classifier model weights not loaded. Train or download the model first."}
        result["status"] = "success"
        return result
    except Exception as e:
        return {"status": "error", "message": str(e)}
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _run_m3(data: bytes, model_select: Optional[str] = None) -> dict:
    """M3 — Part Segmentation with overlay visualization."""
    from app.services.part_segmenter import PartSegmenter

    img = _read_image(data)
    segmenter = PartSegmenter(model_select=model_select)
    result = segmenter.segment(img)

    # Generate overlay visualization
    overlay = img.copy()
    parts = result.get("parts", [])

    # Color palette for parts (high-fidelity tailored colors)
    colors = [
        (230, 25, 75),   # Red
        (60, 180, 75),   # Green
        (255, 225, 25),  # Yellow
        (0, 130, 200),   # Blue
        (245, 130, 48),  # Orange
        (145, 30, 180),  # Purple
        (70, 240, 240),  # Cyan
        (240, 50, 230),  # Magenta
        (210, 245, 60),  # Lime
        (250, 190, 212), # Pink
        (0, 128, 128),   # Teal
        (220, 190, 255), # Lavender
        (170, 110, 40),  # Brown
        (255, 250, 200), # Beige
        (128, 0, 0),     # Maroon
        (170, 255, 195), # Mint
        (128, 128, 0),   # Olive
        (255, 215, 180), # Coral
        (0, 0, 128),     # Navy
    ]

    for idx, part in enumerate(parts):
        polygon = part.get("polygon")
        bbox = part.get("bounding_box", [])
        color = colors[idx % len(colors)]

        # Get coordinates for bounding box and polygon drawing
        if len(bbox) >= 4:
            x1, y1, x2, y2 = map(int, bbox)
        elif polygon and len(polygon) > 0:
            xs, ys = [], []
            contours_list = [polygon] if isinstance(polygon[0][0], (int, float)) else polygon
            for contour in contours_list:
                for p in contour:
                    xs.append(p[0])
                    ys.append(p[1])
            if xs and ys:
                x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
            else:
                continue
        else:
            continue

        # Draw precise polygon mask if available
        if polygon and len(polygon) > 0:
            contours_list = [polygon] if isinstance(polygon[0][0], (int, float)) else polygon
            overlay_temp = overlay.copy()
            for contour in contours_list:
                if len(contour) >= 3:
                    pts = np.array(contour, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(overlay_temp, [pts], color)
            cv2.addWeighted(overlay_temp, 0.4, overlay, 0.6, 0, overlay)
            for contour in contours_list:
                if len(contour) >= 3:
                    pts = np.array(contour, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(overlay, [pts], True, color, 2, lineType=cv2.LINE_AA)
        else:
            overlay_temp = overlay.copy()
            cv2.rectangle(overlay_temp, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay_temp, 0.3, overlay, 0.7, 0, overlay)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        # Draw label text at premium spatial-density heuristic position
        part_name = part.get('name', 'unknown')
        is_inferred = part.get("inferred", False)
        label = f"{part_name}"
        if is_inferred:
            label += " (est.)"
        conf = part.get('confidence', 0)
        label_full = f"{label} {conf:.0%}"

        font_scale = 0.45
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label_full, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        # Heuristic spatial-density label positioning
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        if polygon and len(polygon) > 0:
            try:
                contours_list = [polygon] if isinstance(polygon[0][0], (int, float)) else polygon
                best_contour = None
                max_area = -1
                for contour in contours_list:
                    if len(contour) >= 3:
                        pts = np.array(contour, dtype=np.int32).reshape((-1, 1, 2))
                        area = cv2.contourArea(pts)
                        if area > max_area:
                            max_area = area
                            best_contour = pts

                if best_contour is not None and max_area > 100:
                    pts_flat = best_contour.reshape(-1, 2)
                    h_bbox = y2 - y1
                    if part_name in ["windshield", "rear_window", "roof"]:
                        threshold_y = y1 + int(h_bbox * 0.35)
                        filtered_pts = pts_flat[pts_flat[:, 1] < threshold_y]
                    elif part_name in ["front_bumper", "rear_bumper", "front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"]:
                        threshold_y = y1 + int(h_bbox * 0.50)
                        filtered_pts = pts_flat[pts_flat[:, 1] > threshold_y]
                    else:
                        filtered_pts = pts_flat

                    if len(filtered_pts) >= 3:
                        M = cv2.moments(filtered_pts.reshape((-1, 1, 2)))
                        if M["m00"] > 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                        else:
                            cx = int(np.mean(filtered_pts[:, 0]))
                            cy = int(np.mean(filtered_pts[:, 1]))
                    else:
                        M = cv2.moments(best_contour)
                        if M["m00"] > 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
            except Exception:
                pass

        # Center label box at (cx, cy)
        lx = int(cx - tw / 2)
        ly = int(cy + th / 2)

        h_img, w_img = overlay.shape[:2]
        lx = max(10, min(lx, w_img - tw - 10))
        ly = max(th + 10, min(ly, h_img - 10))

        cv2.rectangle(overlay, (lx - 4, ly - th - 6), (lx + tw + 4, ly + 2), color, -1)
        cv2.putText(overlay, label_full, (lx, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)

    # Add header bar
    h, w = overlay.shape[:2]
    cv2.rectangle(overlay, (0, 0), (w, 40), (20, 20, 20), -1)
    header_text = f"Parts Detected: {len(parts)} | Model: {result.get('model_used', 'unknown')}"
    cv2.putText(overlay, header_text, (15, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    result["overlay_image_b64"] = _image_to_b64(overlay)
    result["status"] = "success"
    return result


def _run_m4(data: bytes) -> dict:
    """M4 — Damage Segmentation + Classification + Severity with polygon overlay."""
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced
    from app.services.part_segmenter import PartSegmenter

    img = _read_image(data)

    # Run M3 first to get parts (for damage-to-part assignment)
    segmenter = PartSegmenter()
    parts_result = segmenter.segment(img)

    # Run damage analysis
    analyzer = DamageAnalyzerEnhanced()
    result = analyzer.analyze(img, parts=parts_result.get("parts", []))

    # Generate overlay visualization with polygon masks
    overlay = img.copy()
    damages = result.get("damages", [])
    severity_info = result.get("severity", {})

    # Color map for damage classes
    damage_colors = {
        "crack":            (0, 0, 255),
        "glass shatter":    (255, 0, 0),
        "lamp broken":      (0, 255, 0),
        "tire flat":        (128, 128, 0),
        "broken-part":      (0, 0, 255),      # Red
        "major-damage":     (128, 0, 128),     # Purple
        "windscreen-damage":(255, 0, 0),       # Blue
        "dent":             (0, 165, 255),     # Orange
        "paint-damage":     (255, 255, 0),     # Cyan
        "surface-damage":   (255, 128, 0),     # Orange
        "light-damage":     (0, 255, 0),       # Green
        "scratch":          (0, 255, 255),     # Yellow
    }
    default_color = (128, 128, 128)

    severity_colors = {
        "negligible": (0, 255, 0),
        "minor":      (0, 255, 0),
        "moderate":   (0, 165, 255),
        "severe":     (0, 0, 255),
    }

    for idx, dmg in enumerate(damages):
        polygon = dmg.get("polygon", [])
        bbox = dmg.get("bounding_box", [])
        damage_class = dmg.get("damage_class", dmg.get("damage_type", "unknown"))
        confidence = dmg.get("confidence", 0)
        part_name = dmg.get("part_name", "unknown")
        dmg_type = dmg.get("damage_type", "unknown")

        color = damage_colors.get(damage_class, default_color)

        # Draw polygon mask (filled semi-transparent with glowing borders)
        if polygon and len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
            overlay_temp = overlay.copy()
            cv2.fillPoly(overlay_temp, [pts], color)
            # 30% fill opacity
            cv2.addWeighted(overlay_temp, 0.30, overlay, 0.70, 0, overlay)

            # Glowing neon borders
            glow = overlay.copy()
            cv2.polylines(glow, [pts], isClosed=True, color=color, thickness=6, lineType=cv2.LINE_AA)
            cv2.addWeighted(glow, 0.40, overlay, 0.60, 0, overlay)
            cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

            # Label at polygon centroid
            M = cv2.moments(pts)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            elif bbox and len(bbox) >= 4:
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
            else:
                cx, cy = 50, 50 + idx * 30

        elif bbox and len(bbox) >= 4:
            # Fallback: draw bbox if no polygon
            x1, y1, x2, y2 = map(int, bbox)
            overlay_temp = overlay.copy()
            cv2.rectangle(overlay_temp, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay_temp, 0.25, overlay, 0.75, 0, overlay)

            # Glowing fallback bbox borders
            glow = overlay.copy()
            cv2.rectangle(glow, (x1, y1), (x2, y2), color, 6, lineType=cv2.LINE_AA)
            cv2.addWeighted(glow, 0.40, overlay, 0.60, 0, overlay)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
        else:
            continue

        # Draw unified glassmorphic tag
        dmg_title = dmg_type.replace('_', ' ').replace('-', ' ').title()
        part_title = part_name.replace('_', ' ').replace('-', ' ').title()
        full_label = f"#{idx+1} {dmg_title} ({confidence:.0%}) | {part_title}"
        font_scale = 0.42
        font_thickness = 1

        (tw, th), baseline = cv2.getTextSize(full_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

        # Position tag centered above centroid
        lx = cx - tw // 2
        ly = cy - 5

        # Keep inside image bounds
        h_img, w_img = overlay.shape[:2]
        lx = max(15, min(lx, w_img - tw - 15))
        ly = max(th + 15, min(ly, h_img - 15))

        # Semi-transparent dark background (75% opacity)
        bg_rect = overlay.copy()
        cv2.rectangle(bg_rect, (lx - 8, ly - th - 6), (lx + tw + 8, ly + baseline + 4), (18, 18, 18), -1)
        cv2.addWeighted(bg_rect, 0.75, overlay, 0.25, 0, overlay)

        # Border and vertical indicator line
        cv2.rectangle(overlay, (lx - 8, ly - th - 6), (lx + tw + 8, ly + baseline + 4), color, 1, lineType=cv2.LINE_AA)
        cv2.rectangle(overlay, (lx - 8, ly - th - 6), (lx - 5, ly + baseline + 4), color, -1)

        # White text
        cv2.putText(overlay, full_label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), font_thickness, lineType=cv2.LINE_AA)

    # Header bar with severity info
    h, w = overlay.shape[:2]
    severity_level = severity_info.get("severity_level", "unknown")
    severity_score = severity_info.get("severity_score", 0)
    sev_color = severity_colors.get(severity_level, (128, 128, 128))

    cv2.rectangle(overlay, (0, 0), (w, 45), (0, 0, 0), -1)
    cv2.rectangle(overlay, (10, 10), (10 + int(severity_score * 200), 30), sev_color, -1)
    cv2.rectangle(overlay, (10, 10), (210, 30), (255, 255, 255), 2)

    model_used = result.get("model_profile", result.get("model_used", "unknown"))
    header = f"Damages: {len(damages)} | Severity: {severity_level.upper()} ({severity_score:.2f}) | Model: {model_used}"
    cv2.putText(overlay, header, (220, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    result["overlay_image_b64"] = _image_to_b64(overlay)
    result["status"] = "success" if result.get("model_used") != "unavailable" else "unavailable"
    return result


def _run_m5(data: bytes) -> dict:
    from app.services.depth_estimator import DepthEstimator
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced
    from app.services.part_segmenter import PartSegmenter

    img = _read_image(data)

    segmenter = PartSegmenter()
    parts_result = segmenter.segment(img)
    parts = parts_result.get("parts", [])

    analyzer = DamageAnalyzerEnhanced()
    m4_result = analyzer.analyze(img, parts=parts)
    damages = m4_result.get("damages", [])
    severity = m4_result.get("severity", {})

    # W08: M5 needs vehicle_info. vehicle_type selects the real-world width
    # used by the image-plane scale's fallback branches. M2 supplies the type
    # (and no bounding box), so it is cheap to run here; if it fails we say so
    # by falling back to the documented default rather than pretending.
    vehicle_info = {"vehicle_type": "CAR", "confidence": 0.0, "source": "default"}
    try:
        import tempfile
        from app.services.vehicle_classifier import VehicleClassifier

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            cv2.imwrite(tmp.name, img)
            tmp_path = tmp.name
        try:
            vr = VehicleClassifier().classify(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        if vr and vr.get("vehicle_type"):
            vehicle_info = {
                "vehicle_type": vr["vehicle_type"],
                "confidence": vr.get("confidence", 0.0),
                "raw_class": vr.get("raw_class"),
                "source": "M2",
            }
    except Exception as e:
        logger.warning(f"[M5] vehicle_info unavailable, using default: {e}")

    estimator = DepthEstimator()
    result = estimator.estimate(
        image=img,
        damages=damages,
        vehicle_info=vehicle_info,
        parts=parts,
        severity=severity,
    )

    # ── Visualizations from M5 saved files ──
    depth_path = result.get("depth_map_path")
    if depth_path and Path(depth_path).exists():
        depth_vis = cv2.imread(depth_path)
        if depth_vis is not None:
            result["depth_map_b64"] = _image_to_b64(depth_vis)
            overlay = cv2.addWeighted(img, 0.5, depth_vis, 0.5, 0)
            result["depth_overlay_b64"] = _image_to_b64(overlay)

    analyses = result.get("analyses", [])
    if analyses:
        risk_img = img.copy()
        for a in analyses:
            bbox = a.get("bbox", [])
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bbox]
            prob = a.get("internal_damage_prediction", {}).get("probability", 0)
            risk_level = a.get("internal_damage_prediction", {}).get("risk_level", "UNKNOWN")
            color = (0, 255, 0) if risk_level == "LOW" else \
                    (0, 255, 255) if risk_level == "MODERATE" else \
                    (0, 128, 255) if risk_level == "HIGH" else (0, 0, 255)
            cv2.rectangle(risk_img, (x1, y1), (x2, y2), color, 2)
            label = f"{a.get('part_name', '?')}: {prob:.0%} ({risk_level})"
            cv2.putText(risk_img, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        result["risk_overlay_b64"] = _image_to_b64(risk_img)

    result["vehicle_info"] = vehicle_info
    result["damages_used"] = len(damages)
    result["damages"] = damages
    # NOTE: status is deliberately NOT set here. M5 sets it truthfully —
    # "degraded" when no metric depth model produced the numbers — and
    # overwriting it to "success" is how a broken measurement once looked fine.
    return result


def _run_m6(data: bytes) -> dict:
    """Return a public-guide indicative range plus reviewer quote inputs."""
    from app.pipeline.orchestrator import PipelineOrchestrator

    image = _read_image(data)
    analysis = PipelineOrchestrator().run(
        image,
        image_bytes=data,
        modules=["M6"],
    )
    vehicle = analysis.get("vehicle_id") or {}
    damages = analysis.get("damages") or []
    m5_result = analysis.get("depth_estimation") or {}
    m4_ran = "M4" in analysis.get("modules_executed", [])
    scope_items = []
    for index, damage in enumerate(damages, start=1):
        damage_type = str(damage.get("damage_type") or damage.get("damage_class") or "unclassified damage")
        part = str(damage.get("part_name") or damage.get("part") or "unconfirmed component")
        scope_items.append({
            "damage_index": index,
            "damage_type": damage_type,
            "part": part,
            "severity": damage.get("severity"),
            "confidence": damage.get("confidence"),
            "area_percentage": damage.get("area_percentage"),
            "bounding_box": damage.get("bounding_box"),
            "scope_status": "model_suggestion_requires_surveyor_confirmation",
            "description": f"Confirm repair or replacement scope for {part}: {damage_type}",
            "total_cost": None,
            "pricing_status": "awaiting_source_linked_quote",
        })

    vehicle_type = vehicle.get("vehicle_type", "UNKNOWN")
    needs_review = bool(vehicle.get("needs_review")) or vehicle_type == "UNKNOWN"
    from app.services.indicative_repair_estimator import (
        estimate_indicative_repair_ranges,
        m5_review_scope_items,
    )

    indicative = estimate_indicative_repair_ranges(damages if m4_ran else [], vehicle_type)
    m5_items = m5_review_scope_items(m5_result)
    if not m4_ran:
        status = "scope_needs_vehicle_review"
        reason = "Vehicle classification did not permit car-specific damage analysis; confirm vehicle identity and rerun M6."
    elif scope_items and indicative["estimated_range_inr"]:
        status = "indicative_range"
        reason = "Initial range uses broad published India-market repair guides. Confirm the detected part and repair action; a reviewer-supplied quote takes priority when entered."
    elif scope_items:
        status = "range_unavailable"
        reason = "A damage was detected, but public guide data does not support a defensible range for this label. Confirm exact part and repair action or enter a current workshop quote."
    else:
        status = "no_damages_detected"
        reason = "M4 completed without damage findings; no repair-price lines were generated."

    return {
        "status": status,
        "estimate_status": status,
        "pricing_source_status": "public_guide_range_with_reviewer_quote_override",
        "claim_settlement_ready": False,
        "total_cost": None,
        "estimated_range_inr": indicative["estimated_range_inr"],
        "range_basis": indicative["range_basis"],
        "as_of_date": indicative["as_of_date"],
        "currency": "INR",
        "reason": reason,
        "vehicle": {
            "vehicle_type": vehicle_type,
            "display_name": vehicle.get("display_name"),
            "confidence": vehicle.get("confidence"),
            "needs_review": needs_review,
            "make_model_variant_year": None,
        },
        "damages_detected": len(scope_items),
        "cost_breakdown": indicative["cost_breakdown"] + m5_items,
        "m5_review_scope": m5_items,
        "m5_review_count": len(m5_items),
        "price_guide_sources": indicative["price_guide_sources"],
        "required_quote_inputs": [
            "exact make, model, variant, and model year",
            "surveyor-confirmed repair or replacement action for every listed finding",
            "current workshop/OEM quote with line descriptions, quantities, unit prices, tax, and a source reference",
            "policy wording and deductible details for any later settlement assessment",
        ],
        "notes": [
            "M2/M4 image results are review suggestions; confirm that the labelled part and damage are correct before quoting.",
            "M5 possible internal components are added as unpriced physical-inspection fields; they do not affect the initial guide range until confirmed and priced by a reviewer.",
            "Reviewer-supplied quote totals override the indicative guide range in the UI; the guide range remains available for comparison.",
            "M6 calculates supplied quote arithmetic only; it does not authenticate the provider or decide claim settlement.",
        ],
        "upstream_modules_executed": analysis.get("modules_executed", []),
        "upstream_modules_failed": analysis.get("modules_failed", []),
        "m5_status": m5_result.get("status") if isinstance(m5_result, dict) else None,
    }


def _run_m7(data: bytes) -> dict:
    """M7 module test runs the complete default M0–M7 pipeline for one image."""
    from app.pipeline.orchestrator import PipelineOrchestrator

    img = _read_image(data)
    orchestrator = PipelineOrchestrator()
    result = orchestrator.run(img)

    # Return the report section plus a summary
    return {
        "status": result.get("status", "success"),
        "report": result.get("report", {}),
        "damages_found": len(result.get("damages", [])),
        "severity": result.get("severity", {}),
        "cost": result.get("cost", {}),
        "total_time_ms": result.get("total_time_ms", 0),
        "modules_executed": result.get("modules_executed", []),
        "modules_failed": result.get("modules_failed", []),
    }

