"""
Module Testing API — routes image uploads to real backend services.
Endpoint: POST /api/modules/{module_id}/process
"""
import time
import tempfile
import logging
import base64
import numpy as np
import cv2
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from typing import List, Optional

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
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")

    results = []
    for file in files:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="All files must be images")

        data = await file.read()
        logger.info(f"[{module_id}] Processing: {file.filename} ({len(data)} bytes)")
        start = time.time()

        try:
            output = await _dispatch(module_id, data, model_select) # type: ignore
        except Exception as e:
            logger.exception(f"[{module_id}] Failed: {e}")
            output = {"status": "error", "message": str(e)}

        elapsed_ms = round((time.time() - start) * 1000)
        results.append({
            "module_id": module_id,
            "filename": file.filename,
            "processing_time_ms": elapsed_ms,
            "output": _sanitize(output),
        })

    return results if len(results) > 1 else results[0]


@router.get("/modules/{module_id}/samples")
async def get_samples(module_id: str):
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")

    sample_dir = Path("/home/kartikay/Desktop/car detection/datasets/QuickShare_2603162320")
    if not sample_dir.exists():
        return []

    samples = sorted([
        f.name for f in sample_dir.iterdir()
        if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ])
    return samples


@router.get("/modules/{module_id}/samples/{sample_name}")
async def get_sample_file(module_id: str, sample_name: str):
    from fastapi.responses import FileResponse
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")

    sample_dir = Path("/home/kartikay/Desktop/car detection/datasets/QuickShare_2603162320").resolve()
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
    module_id = module_id.upper()
    if module_id not in VALID_MODULES:
        raise HTTPException(status_code=404, detail=f"Unknown module: {module_id}")

    sample_dir = Path("/home/kartikay/Desktop/car detection/datasets/QuickShare_2603162320").resolve()
    sample_path = (sample_dir / sample_name).resolve()

    if not sample_path.is_relative_to(sample_dir):
        raise HTTPException(status_code=400, detail="Invalid sample name: Path traversal detected")

    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample image not found: {sample_name}")

    with open(sample_path, "rb") as f:
        data = f.read()

    logger.info(f"[{module_id}] Processing sample: {sample_name} ({len(data)} bytes)")
    start = time.time()

    try:
        output = await _dispatch(module_id, data, model_select)
    except Exception as e:
        logger.exception(f"[{module_id}] Failed to process sample: {e}")
        output = {"status": "error", "message": str(e)}

    elapsed_ms = round((time.time() - start) * 1000)
    return {
        "module_id": module_id,
        "filename": sample_name,
        "processing_time_ms": elapsed_ms,
        "output": _sanitize(output),
    }



async def _dispatch(module_id: str, data: bytes, model_select: Optional[str] = None) -> dict:
    if module_id == "M0":
        return _run_m0(data)
    elif module_id == "M2":
        return _run_m2(data)
    elif module_id == "M3":
        return _run_m3(data, model_select)
    elif module_id == "M4":
        return _run_m4(data)
    elif module_id == "M5":
        return _run_m5(data)
    elif module_id == "M6":
        return _run_m6(data)
    elif module_id == "M7":
        return _run_m7(data)
    elif module_id == "M1":
        return _run_m1(data)
    else:
        return DEFERRED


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
        "broken-part":      (0, 0, 255),      # Red
        "major-damage":     (128, 0, 128),     # Purple
        "windscreen-damage":(255, 0, 0),       # Blue
        "dent":             (0, 165, 255),     # Orange
        "paint-damage":     (255, 255, 0),     # Cyan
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

    model_used = result.get("model_used", "unknown")
    header = f"Damages: {len(damages)} | Severity: {severity_level.upper()} ({severity_score:.2f}) | Model: {model_used}"
    cv2.putText(overlay, header, (220, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    result["overlay_image_b64"] = _image_to_b64(overlay)
    result["status"] = "success"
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
    from app.services.cost_estimator_v3 import EnhancedCostEstimator
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced as DamageAnalyzer
    from app.services.part_segmenter import PartSegmenter
    from app.services.depth_estimator import DepthEstimator

    img = _read_image(data)

    segmenter = PartSegmenter()
    parts_result = segmenter.segment(img)
    parts = parts_result.get("parts", [])

    analyzer = DamageAnalyzer()
    m4_result = analyzer.analyze(img, parts=parts)
    damages = m4_result.get("damages", [])
    severity_info = m4_result.get("severity", {})

    try:
        depth_est = DepthEstimator()
        m5_result = depth_est.estimate(
            image=img, damages=damages, parts=parts, severity=severity_info
        )
        analyses = m5_result.get("analyses", [])
    except Exception:
        m5_result = {}
        analyses = []

    # ── Step 3: Cost estimation per damage ──
    estimator = EnhancedCostEstimator()
    vehicle = {
        "brand": "Maruti Suzuki", "model": "Swift", "segment": "hatchback",
        "age_years": 3.0, "vehicle_type": "car",
    }

    part_map = {
        "front_bumper": "front-bumper", "rear_bumper": "rear-bumper",
        "hood": "bonnet", "front_left_door": "doorouter",
        "front_right_door": "doorouter", "rear_left_door": "doorouter",
        "rear_right_door": "doorouter", "windshield": "windscreen",
        "front_left_fender": "fender", "rear_left_fender": "quarter-panel",
        "vehicle_body": "front-bumper",
        # IRDAI part names from M3
        "front-bumper": "front-bumper", "rear-bumper": "rear-bumper",
        "bonnet": "bonnet", "doorouter": "doorouter",
        "windscreen": "windscreen", "fender": "fender",
        "quarter-panel": "quarter-panel", "headlight": "headlight",
        "taillight": "taillight", "side-mirror": "side-mirror",
        "rocker-panel": "rocker-panel", "roof": "roof",
        "boot": "boot", "pillar": "pillar",
    }
    dmg_map = {
        "dent": "dent", "scratch": "scratch", "crack": "crack",
        "shatter": "crack", "deformation": "dent", "paint_damage": "scratch",
        "glass_damage": "crack",
        # IRDAI damage types from M4 segmentation model
        "replacement_required": "dent", "complete_damage": "dent",
        "glass_break": "crack", "partial_damage": "dent",
    }

    line_items = []
    grand_total = 0
    total_gst = 0
    total_depreciation = 0
    total_settlement = 0

    depth_lookup = {
        a["damage_index"]: a.get("depth_analysis", {}).get("baseline_deviation_mm", 0.0)
        for a in analyses if "damage_index" in a
    }

    for idx, dmg in enumerate(damages):
        part_key = part_map.get(dmg.get("part_name", dmg.get("part", "")), "front-bumper")
        dmg_key = dmg_map.get(dmg.get("damage_type", "dent"), "dent")
        sev = dmg.get("severity", "moderate")

        # Get depth multiplier from M5
        depth_mm = depth_lookup.get(idx, 0.0)

        if depth_mm <= 2.0:
            depth_mult = 1.0
        elif depth_mm <= 5.0:
            depth_mult = 1.15
        elif depth_mm <= 10.0:
            depth_mult = 1.35
        else:
            depth_mult = 1.6

        try:
            est = estimator.estimate_damage_cost(
                damage_type=f"{part_key}-{dmg_key}",
                severity=sev,
                vehicle_info=vehicle,
            )
            bd = est.breakdown
            cost = round(bd.claim_settlement_estimate * depth_mult)
            line_items.append({
                "damage_index": idx,
                "part": dmg.get("part_name", dmg.get("part", "unknown")),
                "damage_type": dmg.get("damage_type", "unknown"),
                "severity": sev,
                "depth_mm": round(depth_mm, 2),
                "depth_multiplier": depth_mult,
                "base_repair": bd.base_repair_cost,
                "base_replace": bd.base_replace_cost,
                "base_paint": bd.base_paint_cost,
                "labor": bd.adjusted_labor_cost,
                "subtotal": bd.subtotal_before_gst,
                "gst": bd.total_gst,
                "total_with_gst": bd.total_with_gst,
                "depreciation_pct": bd.depreciation_percent,
                "depreciation_amt": bd.depreciation_amount,
                "settlement": cost,
            })
            grand_total += bd.total_with_gst
            total_gst += bd.total_gst
            total_depreciation += bd.depreciation_amount
            total_settlement += cost
        except Exception:
            fallback = {"minor": 3000, "moderate": 8000, "severe": 15000}.get(sev, 5000)
            cost = round(fallback * depth_mult)
            line_items.append({
                "damage_index": idx,
                "part": dmg.get("part_name", dmg.get("part", "unknown")),
                "damage_type": dmg.get("damage_type", "unknown"),
                "severity": sev,
                "depth_mm": round(depth_mm, 2),
                "depth_multiplier": depth_mult,
                "base_repair": 0, "base_replace": 0, "base_paint": 0,
                "labor": 0, "subtotal": fallback, "gst": 0,
                "total_with_gst": fallback,
                "depreciation_pct": 0, "depreciation_amt": 0,
                "settlement": cost,
            })
            grand_total += fallback
            total_settlement += cost

    # Generate overlay visualization with polygon masks
    overlay = img.copy()
    damage_colors = {
        "broken-part":      (0, 0, 255),      # Red
        "major-damage":     (128, 0, 128),     # Purple
        "windscreen-damage":(255, 0, 0),       # Blue
        "dent":             (0, 165, 255),     # Orange
        "paint-damage":     (255, 255, 0),     # Cyan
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

        # Draw polygon mask (filled semi-transparent)
        if polygon and len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
            overlay_temp = overlay.copy()
            cv2.fillPoly(overlay_temp, [pts], color)
            cv2.addWeighted(overlay_temp, 0.25, overlay, 0.75, 0, overlay)
            cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)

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
            cv2.addWeighted(overlay_temp, 0.2, overlay, 0.8, 0, overlay)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
        else:
            continue

        # Draw label
        label = f"#{idx+1} {dmg_type}"
        label2 = f"{confidence:.0%} | {part_name}"
        font_scale = 0.45

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        lx = max(0, min(cx - tw // 2, overlay.shape[1] - tw - 4))
        ly = max(th + 4, cy - 10)
        cv2.rectangle(overlay, (lx, ly - th - 4), (lx + tw + 4, ly + 2), color, -1)
        cv2.putText(overlay, label, (lx + 2, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

        (tw2, th2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, 1)
        lx2 = max(0, min(cx - tw2 // 2, overlay.shape[1] - tw2 - 4))
        ly2 = ly + 4
        cv2.rectangle(overlay, (lx2, ly2), (lx2 + tw2 + 4, ly2 + th2 + 6), color, -1)
        cv2.putText(overlay, label2, (lx2 + 2, ly2 + th2 + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (255, 255, 255), 1)

    # Header bar with severity info
    h, w = overlay.shape[:2]
    severity_level = severity_info.get("severity_level", "unknown")
    severity_score = severity_info.get("severity_score", 0)
    sev_color = severity_colors.get(severity_level, (128, 128, 128))

    cv2.rectangle(overlay, (0, 0), (w, 45), (0, 0, 0), -1)
    cv2.rectangle(overlay, (10, 10), (10 + int(severity_score * 200), 30), sev_color, -1)
    cv2.rectangle(overlay, (10, 10), (210, 30), (255, 255, 255), 2)

    model_used = m4_result.get("model_used", "unknown")
    header = f"Damages: {len(damages)} | Severity: {severity_level.upper()} ({severity_score:.2f}) | Model: {model_used}"
    cv2.putText(overlay, header, (220, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    return {
        "status": "success",
        "damages_detected": len(damages),
        "overall_severity": severity_info.get("severity_level", "N/A"),
        "severity_score": round(severity_info.get("severity_score", 0), 3),
        "vehicle": {"brand": vehicle["brand"], "model": vehicle["model"], "segment": vehicle["segment"], "age_years": vehicle["age_years"]},
        "line_items": line_items,
        "overlay_image_b64": _image_to_b64(overlay),
        "summary": {
            "grand_total_with_gst": grand_total,
            "total_gst": total_gst,
            "total_depreciation": total_depreciation,
            "total_settlement_estimate": total_settlement,
            "depth_adjusted": any(li["depth_multiplier"] > 1.0 for li in line_items),
        },
    }


def _run_m7(data: bytes) -> dict:
    """M7 — Report Generation (runs M0→M2→M3→M4→M6 internally for single-image test)."""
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

