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


def _image_to_b64(img: np.ndarray, fmt: str = ".jpg") -> str:
    """Encode a BGR numpy image to base64 JPEG/PNG string."""
    ok, buf = cv2.imencode(fmt, img)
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

    # Security: Prevent path traversal
    if ".." in sample_name or "/" in sample_name or "\\" in sample_name:
        raise HTTPException(status_code=400, detail="Invalid sample name")

    sample_path = (sample_dir / sample_name).resolve()
    if not sample_path.is_relative_to(sample_dir):
        raise HTTPException(status_code=400, detail="Path traversal attempt detected")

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

    # Security: Prevent path traversal
    if ".." in sample_name or "/" in sample_name or "\\" in sample_name:
        raise HTTPException(status_code=400, detail="Invalid sample name")

    sample_path = (sample_dir / sample_name).resolve()
    if not sample_path.is_relative_to(sample_dir):
        raise HTTPException(status_code=400, detail="Path traversal attempt detected")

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
    """M5 — 3D Depth Estimation + Volume Quantification with enhanced visualizations."""
    from app.services.depth_estimator import DepthEstimator
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced
    from app.services.part_segmenter import PartSegmenter

    img = _read_image(data)

    # Run M4 first to get damage masks for depth-aware volume computation
    segmenter = PartSegmenter()
    parts_result = segmenter.segment(img)

    analyzer = DamageAnalyzerEnhanced()
    m4_result = analyzer.analyze(img, parts=parts_result.get("parts", []))
    damages = m4_result.get("damages", [])

    # Run M5
    estimator = DepthEstimator()
    result = estimator.estimate(image=img, damages=damages)

    # ── Enhanced Visualizations ──
    depth_colored = result.get("depth_colorized")
    
    if depth_colored is not None and isinstance(depth_colored, np.ndarray):
        h, w = img.shape[:2]
        
        # 1. Colorized depth map (Inferno heat map)
        if depth_colored.shape[:2] != (h, w):
            depth_colored = cv2.resize(depth_colored, (w, h))
        result["depth_map_b64"] = _image_to_b64(depth_colored)

        # 2. Depth overlay — blend depth map with original at 50% opacity
        overlay_50 = cv2.addWeighted(img, 0.5, depth_colored, 0.5, 0)
        result["depth_overlay_b64"] = _image_to_b64(overlay_50)
        
        # 3. Depth overlay — blend at 30% opacity (more subtle)
        overlay_30 = cv2.addWeighted(img, 0.7, depth_colored, 0.3, 0)
        result["depth_overlay_30_b64"] = _image_to_b64(overlay_30)
        
        # 4. Side-by-side comparison
        sidebyside = np.hstack([img, depth_colored])
        result["sidebyside_b64"] = _image_to_b64(sidebyside)
        
        # 5. Depth contours overlay
        depth_gray = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2GRAY)
        contour_img = img.copy()
        
        # Draw contour lines at different depth levels
        for level in range(50, 250, 40):
            _, thresh = cv2.threshold(depth_gray, level, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = (0, 255 - level, level)  # Gradient color
            cv2.drawContours(contour_img, contours, -1, color, 2)
        
        result["depth_contours_b64"] = _image_to_b64(contour_img)
        
        # 6. 3D-style depth visualization with damage highlights
        depth_3d = img.copy()
        
        # Add depth-based shading
        depth_alpha = cv2.cvtColor(depth_gray, cv2.COLOR_GRAY2BGR)
        depth_3d = cv2.addWeighted(depth_3d, 0.6, depth_alpha, 0.4, 0)
        
        # Highlight damage regions with depth information
        for idx, dmg in enumerate(damages):
            bbox = dmg.get("bounding_box", [])
            if len(bbox) >= 4:
                x1, y1, x2, y2 = map(int, bbox)
                
                # Draw damage box with depth-based color
                damage_depth = depth_gray[y1:y2, x1:x2]
                if damage_depth.size > 0:
                    avg_depth = int(np.mean(damage_depth))
                    color = (0, 255 - avg_depth, avg_depth)
                    
                    # Draw box
                    cv2.rectangle(depth_3d, (x1, y1), (x2, y2), color, 3)
                    
                    # Draw depth indicator
                    label = f"#{idx+1} Depth: {avg_depth}"
                    cv2.putText(depth_3d, label, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        result["depth_3d_highlight_b64"] = _image_to_b64(depth_3d)
        
        # 7. Heatmap with damage annotations
        heatmap = depth_colored.copy()
        
        # Add header
        cv2.rectangle(heatmap, (0, 0), (w, 40), (0, 0, 0), -1)
        header_text = f"Depth Analysis: {len(damages)} damage(s) | Max Depth: {result.get('max_deformation_depth_mm', 0):.1f}mm"
        cv2.putText(heatmap, header_text, (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Pre-build depth info map to optimize from O(N*M) to O(N)
        per_damage = result.get("per_damage", [])
        depth_info_map = {pd.get("damage_index"): pd for pd in per_damage if "damage_index" in pd}

        # Annotate damages
        # ⚡ Bolt Optimization: O(N) lookup dictionary for depth data instead of O(N*M) nested loops
        per_damage = result.get("per_damage", [])
        depth_lookup = {pd.get("damage_index"): pd for pd in per_damage if "damage_index" in pd}

        for idx, dmg in enumerate(damages):
            bbox = dmg.get("bounding_box", [])
            if len(bbox) >= 4:
                x1, y1, x2, y2 = map(int, bbox)
                
                # Find corresponding depth data
                depth_info = depth_lookup.get(idx)
                
                if depth_info:
                    depth_mm = depth_info.get("deformation_depth_mm", 0)
                    volume_cm3 = depth_info.get("damage_volume_cm3", 0)
                    
                    # Color based on depth
                    if depth_mm > 7:
                        color = (0, 0, 255)  # Red - deep
                    elif depth_mm > 3:
                        color = (0, 165, 255)  # Orange - moderate
                    else:
                        color = (0, 255, 255)  # Yellow - shallow
                    
                    # Draw box
                    cv2.rectangle(heatmap, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label with depth info
                    label = f"#{idx+1}: {depth_mm:.1f}mm"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(heatmap, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(heatmap, label, (x1 + 2, y1 - 4),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        result["depth_heatmap_annotated_b64"] = _image_to_b64(heatmap)
        
    else:
        result["depth_map_b64"] = None
        result["depth_overlay_b64"] = None
        result["depth_overlay_30_b64"] = None
        result["sidebyside_b64"] = None
        result["depth_contours_b64"] = None
        result["depth_3d_highlight_b64"] = None
        result["depth_heatmap_annotated_b64"] = None

    # Remove non-serializable numpy arrays from result
    result.pop("depth_map", None)
    result.pop("depth_map_metric", None)
    result.pop("depth_colorized", None)

    result["status"] = "success"
    result["damages_used"] = len(damages)
    result["damages"] = damages  # Pass damage info for the frontend table
    return result


def _run_m6(data: bytes) -> dict:
    """M6 — ICVE Cost Estimation. Runs M4 internally, then costs each damage."""
    from app.services.cost_estimator_v3 import EnhancedCostEstimator
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced as DamageAnalyzer
    from app.services.part_segmenter import PartSegmenter
    from app.services.depth_estimator import DepthEstimator

    img = _read_image(data)

    # ── Step 1: Run M4 to detect damages ──
    segmenter = PartSegmenter()
    parts_result = segmenter.segment(img)
    analyzer = DamageAnalyzer()
    m4_result = analyzer.analyze(img, parts=parts_result.get("parts", []))
    damages = m4_result.get("damages", [])
    severity_info = m4_result.get("severity", {})

    # ── Step 2: Run M5 for depth data ──
    try:
        depth_est = DepthEstimator()
        m5_result = depth_est.estimate(image=img, damages=damages)
        per_damage_depths = m5_result.get("per_damage", [])
    except Exception:
        m5_result = {}
        per_damage_depths = []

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

    # ⚡ Bolt Optimization: O(N) lookup dictionary for depth data instead of O(N*M) nested loops
    depth_lookup = {m5d.get("damage_index"): m5d.get("deformation_depth_mm", 0.0) for m5d in per_damage_depths if "damage_index" in m5d}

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

