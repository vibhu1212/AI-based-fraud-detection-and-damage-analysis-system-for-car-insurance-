"""
FastAPI router for the Classification Experiment playground (M3-cls).
Serves:
  - GET  /api/classification/status          → pipeline status + checkpoint presence
  - GET  /api/classification/stats           → dataset stats, training logs, eval results
  - POST /api/classification/predict         → run inference with one/all models on uploaded image
  - GET  /api/classification/confusion/{tag} → serve confusion matrix PNG
  - GET  /api/classification/report/{tag}    → classification report text
"""

from __future__ import annotations
import base64, json, time, warnings
from pathlib import Path
from typing import Literal, Optional

# Silence all UserWarnings (especially from PIL / TiffImagePlugin on workers)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*EXIF.*")
warnings.filterwarnings("ignore", message=".*Truncated.*")

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
import torch
from torchvision import transforms, models
from torchvision.models import EfficientNet_B3_Weights
import torch.nn as nn
from PIL import Image, ImageFile
import io

ImageFile.LOAD_TRUNCATED_IMAGES = True


router = APIRouter(prefix="/api/classification", tags=["classification"])

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parents[3]
EXP_DIR   = BASE_DIR / "backend" / "classification_experiment"
STATS_DIR = EXP_DIR / "stats"
LOG_DIR   = EXP_DIR / "training_logs"
EVAL_DIR  = EXP_DIR / "evaluation"
CKPT_DIR  = EXP_DIR / "checkpoints"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 300

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Lazy-loaded model cache
_model_cache: dict[str, nn.Module] = {}
_model_mtimes: dict[str, float] = {}
_unified_classes: list[str] | None = None
_segmenter_cache: dict[str, any] = {}


def _load_segmenter(tag: str) -> any:
    if tag not in _segmenter_cache:
        from app.services.part_segmenter import PartSegmenter
        # If tag is combined or google or surveyor, use it. Otherwise default to combined
        model_select = tag if tag in ["surveyor", "google", "combined"] else "combined"
        _segmenter_cache[tag] = PartSegmenter(model_select=model_select)
    return _segmenter_cache[tag]


def normalize_name(name: str) -> str:
    name = name.lower()
    for word in ["cover", "assembly", "-bonnet", "glass-", "glass", "lid", "panel", "running", "board", "between", "doors", "joint", "left", "right", "side"]:
        name = name.replace(word, "")
    return name.replace("_", "").replace("-", "").replace(" ", "")


def _generate_overlay(img_cv: np.ndarray, parts: list[dict], model_name: str) -> str:
    overlay = img_cv.copy()
    colors = [
        (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
        (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
        (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
        (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195),
        (128, 128, 0), (255, 215, 180), (0, 0, 128)
    ]
    
    for idx, part in enumerate(parts):
        polygon = part.get("polygon")
        bbox = part.get("bounding_box", [])
        color = colors[idx % len(colors)]
        
        # Parse coordinates
        if len(bbox) >= 4:
            x1, y1, x2, y2 = map(int, bbox)
        elif polygon and len(polygon) > 0:
            xs = []
            ys = []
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
            
        # Label text positioning
        part_name = part.get("name", "unknown")
        conf = part.get("confidence", 0)
        label_full = f"{part_name} {conf:.0%}"
        
        font_scale = 0.45
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label_full, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Center label box at (cx, cy)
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
                    M = cv2.moments(best_contour)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
            except Exception:
                pass
                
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
    header_text = f"Parts Classified: {len(parts)} | Model: {model_name}"
    cv2.putText(overlay, header_text, (15, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, lineType=cv2.LINE_AA)
               
    # Encode BGR image to base64 JPEG
    ok, buf = cv2.imencode(".jpg", overlay)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")



def _load_classes() -> list[str]:
    global _unified_classes
    if _unified_classes is None:
        p = STATS_DIR / "unified_classes.json"
        if p.exists():
            with open(p) as f:
                _unified_classes = json.load(f)["classes"]
        else:
            _unified_classes = []
    return _unified_classes


def _load_model(tag: str) -> nn.Module | None:
    ckpt = CKPT_DIR / f"best_{tag}.pt"
    if not ckpt.exists():
        return None
    
    mtime = ckpt.stat().st_mtime
    if tag in _model_cache and _model_mtimes.get(tag) == mtime:
        return _model_cache[tag]

    classes = _load_classes()
    num_cls = len(classes)
    if num_cls == 0:
        return None
    m = models.efficientnet_b3(weights=None)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_cls),
    )
    try:
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        m.to(DEVICE)
    except Exception as e:
        err_msg = str(e).lower()
        if "out of memory" in err_msg or "cuda" in err_msg or "allocation" in err_msg:
            # Fall back to CPU
            m.load_state_dict(torch.load(ckpt, map_location=torch.device("cpu")))
            m.to(torch.device("cpu"))
        else:
            raise e
    m.eval()
    _model_cache[tag] = m
    _model_mtimes[tag] = mtime
    return m


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@router.get("/status")
def get_status():
    """Return which steps have been completed."""
    classes = _load_classes()
    checkpoints = {}
    for tag in ["surveyor", "google", "combined"]:
        checkpoints[tag] = (CKPT_DIR / f"best_{tag}.pt").exists()
    eval_done = (EVAL_DIR / "all_results.json").exists()
    dataset_done = (STATS_DIR / "dataset_stats.json").exists()
    excel_done = (EXP_DIR / "classification_experiment_results.xlsx").exists()

    return {
        "dataset_prepared": dataset_done,
        "unified_classes": classes,
        "num_classes": len(classes),
        "checkpoints": checkpoints,
        "evaluation_done": eval_done,
        "excel_done": excel_done,
        "device": str(DEVICE),
    }


@router.get("/stats")
def get_stats():
    """Return all experiment data: dataset stats, training logs, eval results."""
    out = {}

    ds_path = STATS_DIR / "dataset_stats.json"
    if ds_path.exists():
        with open(ds_path) as f:
            out["dataset_stats"] = json.load(f)

    tr_path = LOG_DIR / "training_summary.json"
    if tr_path.exists():
        with open(tr_path) as f:
            out["training_summary"] = json.load(f)

    ev_path = EVAL_DIR / "all_results.json"
    if ev_path.exists():
        with open(ev_path) as f:
            out["evaluation"] = json.load(f)

    # Include full splits (train/valid/test) from latest retraining
    splits_path = EVAL_DIR / "full_splits_metrics.json"
    if splits_path.exists():
        with open(splits_path) as f:
            out["full_splits"] = json.load(f)

    cls_path = STATS_DIR / "unified_classes.json"
    if cls_path.exists():
        with open(cls_path) as f:
            out["classes"] = json.load(f)["classes"]

    # Surface generated_at from all_results if present
    if "evaluation" in out:
        out["generated_at"] = out["evaluation"].get("generated_at", "unknown")

    return out


@router.get("/splits")
def get_splits():
    """Return train/valid/test split metrics from the latest retraining."""
    path = EVAL_DIR / "full_splits_metrics.json"
    if not path.exists():
        raise HTTPException(404, "Split metrics not found – run the pipeline first")
    with open(path) as f:
        return json.load(f)


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Query("all", description="surveyor | google | combined | all"),
):
    """Run EfficientNet-B3 classification on uploaded image."""
    classes = _load_classes()
    if not classes:
        raise HTTPException(503, "Unified class list not found – run Step 1 first")

    # Load image
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Cannot open image: {e}")

    try:
        nparr = np.frombuffer(contents, np.uint8)
        img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception:
        img_cv = None

    run_device = DEVICE
    try:
        tensor = EVAL_TF(img).unsqueeze(0).to(run_device)
    except Exception as e:
        err_msg = str(e).lower()
        if "out of memory" in err_msg or "cuda error" in err_msg or "allocation" in err_msg:
            run_device = torch.device("cpu")
            tensor = EVAL_TF(img).unsqueeze(0).to(run_device)
        else:
            raise e

    tags = ["surveyor", "google", "combined"] if model == "all" else [model]
    predictions = {}

    for tag in tags:
        m = _load_model(tag)
        if m is None:
            predictions[tag] = {"error": f"Checkpoint not found for '{tag}'"}
            continue

        try:
            m.to(run_device)
        except Exception:
            run_device = torch.device("cpu")
            m.to(run_device)
            tensor = tensor.to(run_device)

        t0 = time.time()
        try:
            with torch.no_grad():
                logits = m(tensor)
                probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
        except Exception as e:
            err_msg = str(e).lower()
            if "out of memory" in err_msg or "cuda" in err_msg or "allocation" in err_msg:
                run_device = torch.device("cpu")
                m.to(run_device)
                tensor = tensor.to(run_device)
                with torch.no_grad():
                    logits = m(tensor)
                    probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
            else:
                raise e
        elapsed = round((time.time() - t0) * 1000, 1)

        # Top-5
        top5_idx  = probs.argsort()[::-1][:5]
        top5 = [
            {"class": classes[i], "class_idx": int(i), "probability": round(float(probs[i]), 4)}
            for i in top5_idx
        ]

        # Crop-based Part Classification
        classified_parts = []
        overlay_image_b64 = None

        if img_cv is not None:
            try:
                segmenter = _load_segmenter(tag)
                segment_res = segmenter.segment(img_cv)
                detected_parts = segment_res.get("parts", [])

                for part in detected_parts:
                    yolo_name = part.get("name", "unknown")
                    # Ignore damages - we only classify vehicle parts
                    if yolo_name.lower().startswith("damage"):
                        continue

                    bbox = part.get("bounding_box", [0, 0, 0, 0])
                    h_img, w_img = img_cv.shape[:2]
                    x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
                    x2, y2 = min(w_img, int(bbox[2])), min(h_img, int(bbox[3]))

                    if x2 > x1 and y2 > y1:
                        # Crop part from PIL image for classification
                        crop_pil = img.crop((x1, y1, x2, y2))
                        try:
                            crop_tensor = EVAL_TF(crop_pil).unsqueeze(0).to(run_device)
                            with torch.no_grad():
                                crop_logits = m(crop_tensor)
                                crop_probs = torch.softmax(crop_logits, dim=1)[0].cpu().numpy()
                        except Exception as e:
                            err_msg = str(e).lower()
                            if ("out of memory" in err_msg or "cuda" in err_msg or "allocation" in err_msg) and run_device != torch.device("cpu"):
                                run_device = torch.device("cpu")
                                m.to(run_device)
                                crop_tensor = EVAL_TF(crop_pil).unsqueeze(0).to(run_device)
                                with torch.no_grad():
                                    crop_logits = m(crop_tensor)
                                    crop_probs = torch.softmax(crop_logits, dim=1)[0].cpu().numpy()
                            else:
                                raise e

                        crop_class_idx = int(crop_probs.argmax())
                        crop_class_name = classes[crop_class_idx]
                        crop_confidence = float(crop_probs.max())

                        is_match = normalize_name(crop_class_name) == normalize_name(yolo_name)

                        classified_parts.append({
                            "name": crop_class_name,
                            "confidence": round(crop_confidence, 4),
                            "yolo_name": yolo_name,
                            "yolo_confidence": part.get("confidence", 0.0),
                            "bounding_box": [x1, y1, x2, y2],
                            "polygon": part.get("polygon"),
                            "is_match": is_match
                        })
                
                # Generate overlay
                overlay_image_b64 = _generate_overlay(img_cv, classified_parts, tag)
            except Exception as e:
                # Log or handle segmentation error gracefully
                pass

        predictions[tag] = {
            "top_class": classes[int(probs.argmax())],
            "top_probability": round(float(probs.max()), 4),
            "top5": top5,
            "inference_ms": elapsed,
            "overlay_image_b64": overlay_image_b64,
            "parts": classified_parts
        }

    return {"model_requested": model, "predictions": predictions}


@router.get("/confusion/{tag}")
def get_confusion_matrix(tag: str):
    """Serve confusion matrix PNG for a given model tag."""
    path = (EVAL_DIR / f"confusion_matrix_{tag}.png").resolve()
    # 🛡️ Sentinel: Security fix - Validate user input to prevent path traversal
    if not path.is_relative_to(EVAL_DIR.resolve()):
        raise HTTPException(400, "Invalid tag: Path traversal detected")
    if not path.exists():
        raise HTTPException(404, f"Confusion matrix for '{tag}' not found")
    return FileResponse(str(path), media_type="image/png")


@router.get("/report/{tag}")
def get_classification_report(tag: str):
    """Return classification report text for a given model tag."""
    path = (EVAL_DIR / f"classification_report_{tag}.txt").resolve()
    # 🛡️ Sentinel: Security fix - Validate user input to prevent path traversal
    if not path.is_relative_to(EVAL_DIR.resolve()):
        raise HTTPException(400, "Invalid tag: Path traversal detected")
    if not path.exists():
        raise HTTPException(404, f"Report for '{tag}' not found")
    return {"report": path.read_text()}


@router.get("/per_class/{tag}")
def get_per_class(tag: str):
    """Return per-class metrics JSON for a given model tag."""
    path = (EVAL_DIR / f"eval_{tag}.json").resolve()
    # 🛡️ Sentinel: Security fix - Validate user input to prevent path traversal
    if not path.is_relative_to(EVAL_DIR.resolve()):
        raise HTTPException(400, "Invalid tag: Path traversal detected")
    if not path.exists():
        raise HTTPException(404, f"Evaluation for '{tag}' not found")
    with open(path) as f:
        return json.load(f)


@router.get("/comparative")
def get_comparative():
    """Return comparative analysis JSON."""
    path = EVAL_DIR / "comparative_analysis.json"
    if not path.exists():
        raise HTTPException(404, "Comparative analysis not found – run Step 3 first")
    with open(path) as f:
        return json.load(f)


@router.get("/excel")
def download_excel():
    """Download the generated Excel workbook."""
    path = EXP_DIR / "classification_experiment_results.xlsx"
    if not path.exists():
        raise HTTPException(404, "Excel workbook not found – run Step 4 first")
    return FileResponse(str(path),
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        filename="classification_experiment_results.xlsx")
