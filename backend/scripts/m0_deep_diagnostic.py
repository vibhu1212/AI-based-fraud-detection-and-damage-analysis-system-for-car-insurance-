"""
M0 Deep Diagnostic — processes all images through the PII masker and logs
detailed info about YOLO plate detections, OCR results, and validation outcomes.

Run: cd backend && python scripts/m0_deep_diagnostic.py
"""
import sys, os, json, logging, time
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Enable DEBUG logging for pii_masker to capture all OCR details
logging.basicConfig(level=logging.DEBUG, format="%(name)s %(levelname)s: %(message)s")
# Suppress noisy ultralytics logs
logging.getLogger("ultralytics").setLevel(logging.WARNING)

import cv2
import numpy as np
from app.services.pii_masker import (
    redact,
    _load_plate_model,
    _load_ocr_reader,
    _load_face_model,
    PLATE_CONFIDENCE,
    PLATE_IMGSZ,
    NMS_IOU_THRESHOLD,
    _apply_nms,
    _validate_plate_with_ocr,
    INDIAN_PLATE_PATTERNS,
)

IMAGE_DIR = Path(__file__).parent.parent.parent / "datasets" / "QuickShare_2603162320"
OUTPUT_DIR = Path(__file__).parent.parent / "output" / "m0_diagnostic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_diagnostic():
    # Find all images
    image_files = sorted(
        f for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        for f in IMAGE_DIR.glob(ext)
    )

    if not image_files:
        print(f"No images found in {IMAGE_DIR}")
        return

    print(f"Found {len(image_files)} images in {IMAGE_DIR}")
    print("=" * 90)

    # Load models once
    plate_model = _load_plate_model()
    ocr_reader = _load_ocr_reader()
    face_model = _load_face_model()

    print(f"Plate model: {'LOADED' if plate_model else 'NOT FOUND'}")
    print(f"Face model:  {'LOADED' if face_model else 'NOT FOUND'}")
    print(f"PaddleOCR:   {'LOADED' if ocr_reader else 'NOT FOUND'}")
    print(f"Plate conf:  {PLATE_CONFIDENCE} | imgsz: {PLATE_IMGSZ}")
    print("=" * 90)

    results = []

    for idx, img_path in enumerate(image_files):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{idx+1:3d}] {img_path.name:40s} — FAILED TO LOAD")
            continue

        h, w = img.shape[:2]

        # ── Step 1: YOLO plate detection ──────────────────────────
        yolo_detections = []
        if plate_model is not None:
            preds = plate_model(img, verbose=False, conf=PLATE_CONFIDENCE, imgsz=PLATE_IMGSZ)
            for box in preds[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bw, bh = x2 - x1, y2 - y1
                conf = float(box.conf[0])
                yolo_detections.append({
                    "bbox": (x1, y1, bw, bh),
                    "conf": round(conf, 4),
                    "xyxy": (x1, y1, x2, y2),
                })

        # NMS
        if yolo_detections:
            boxes = [d["bbox"] for d in yolo_detections]
            confs = [d["conf"] for d in yolo_detections]
            keep = _apply_nms(boxes, confs, NMS_IOU_THRESHOLD)
            yolo_detections = [yolo_detections[i] for i in keep]

        # ── Step 2: OCR on each detection ──────────────────────────
        ocr_details = []
        plates_validated = 0

        for det in yolo_detections:
            x, y, bw, bh = det["bbox"]
            conf = det["conf"]

            # Try OCR on raw + enhanced
            crop = img[max(0, y):y+bh, max(0, x):x+bw]
            if crop.size == 0:
                ocr_details.append({**det, "ocr_raw": "", "ocr_enhanced": "", "validated": False, "reason": "empty crop"})
                continue

            # Try PaddleOCR on the crop directly
            ocr_raw = ""
            ocr_enhanced = ""
            try:
                res_raw = ocr_reader.ocr(crop, cls=True)
                if res_raw and res_raw[0]:
                    ocr_raw = " | ".join(str(line[1][0]) for line in res_raw[0] if line and len(line) >= 2)
            except Exception as e:
                ocr_raw = f"ERROR: {e}"

            # Enhanced preprocessing version
            try:
                target_w = max(200, int(bw * 2.5))
                scale = target_w / max(bw, 1)
                up = cv2.resize(crop, (target_w, int(bh * scale)), interpolation=cv2.INTER_CUBIC)
                gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                denoised = cv2.fastNlMeansDenoising(enhanced, h=8, templateWindowSize=7, searchWindowSize=21)
                res_enh = ocr_reader.ocr(denoised, cls=True)
                if res_enh and res_enh[0]:
                    ocr_enhanced = " | ".join(str(line[1][0]) for line in res_enh[0] if line and len(line) >= 2)
                else:
                    ocr_enhanced = "(empty)"
            except Exception as e:
                ocr_enhanced = f"ERROR: {e}"

            # Validate
            is_valid = _validate_plate_with_ocr(img, x, y, bw, bh, conf=conf)

            ocr_details.append({
                "bbox": det["bbox"],
                "conf": conf,
                "ocr_raw": ocr_raw,
                "ocr_enhanced": ocr_enhanced,
                "validated": is_valid,
            })
            if is_valid:
                plates_validated += 1

        # ── Step 3: Full redact (what the user actually gets) ─────
        redacted_img, metadata = redact(img, enable_damage_awareness=True)

        # Save redacted image
        cv2.imwrite(str(OUTPUT_DIR / f"redacted_{img_path.name}"), redacted_img)

        # Save original alongside for comparison
        cv2.imwrite(str(OUTPUT_DIR / f"original_{img_path.name}"), img)

        record = {
            "file": img_path.name,
            "resolution": f"{w}x{h}",
            "yolo_plates_found": len(yolo_detections),
            "ocr_validated": plates_validated,
            "final_plates_blurred": metadata.get("plates_blurred", 0),
            "faces_detected": metadata.get("faces_detected", 0),
            "faces_blurred": metadata.get("faces_blurred", 0),
            "detections": ocr_details,
        }
        results.append(record)

        # Print summary line
        yolo_n = len(yolo_detections)
        tag = "✓" if plates_validated > 0 else ("⚠" if yolo_n > 0 else "○")
        print(
            f"[{idx+1:3d}] {img_path.name:40s} {tag} "
            f"YOLO={yolo_n}  OCR_valid={plates_validated}  "
            f"blurred={metadata.get('plates_blurred',0)}  "
            f"faces={metadata.get('faces_blurred',0)}"
        )

        # Print per-detection OCR detail if there were detections
        for d in ocr_details:
            raw = d.get("ocr_raw", "")[:60]
            enh = d.get("ocr_enhanced", "")[:60]
            v = "✓" if d.get("validated") else "✗"
            print(f"      conf={d['conf']:.3f}  raw='{raw}'  enh='{enh}'  → {v}")

    # ── Save full JSON report ─────────────────────────────────────
    report_path = OUTPUT_DIR / "diagnostic_report.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print()
    print("=" * 90)
    print(f"REPORT: {report_path}")
    print(f"IMAGES: {OUTPUT_DIR}")

    # Summary stats
    total = len(results)
    with_yolo = sum(1 for r in results if r["yolo_plates_found"] > 0)
    with_valid = sum(1 for r in results if r["ocr_validated"] > 0)
    with_blur = sum(1 for r in results if r["final_plates_blurred"] > 0)
    with_faces = sum(1 for r in results if r["faces_blurred"] > 0)
    with_neither = sum(1 for r in results if r["final_plates_blurred"] == 0 and r["faces_blurred"] == 0)

    print(f"Total images:      {total}")
    print(f"YOLO detections:   {with_yolo} ({with_yolo/total*100:.1f}%)")
    print(f"OCR validated:     {with_valid} ({with_valid/total*100:.1f}%)")
    print(f"Plates blurred:    {with_blur} ({with_blur/total*100:.1f}%)")
    print(f"Faces blurred:     {with_faces} ({with_faces/total*100:.1f}%)")
    print(f"Neither found:     {with_neither}")


if __name__ == "__main__":
    run_diagnostic()
