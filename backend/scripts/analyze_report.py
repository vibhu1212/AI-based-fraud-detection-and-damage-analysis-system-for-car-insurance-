import json
from pathlib import Path

report_path = Path("/home/kartikay/Desktop/car detection/backend/output/m0_diagnostic/diagnostic_report.json")
with open(report_path) as f:
    results = json.load(f)

print("=== DEEP ANALYSIS OF MODULE 0 DETECTION & OCR ISSUES ===")
print(f"{'Image File':<30} | {'YOLO found':<10} | {'OCR valid':<10} | {'Status':<30}")
print("-" * 90)

total_images = len(results)
no_detections = []
rejected_detections = []
validated_detections = []

for r in results:
    file = r["file"]
    yolo_n = r["yolo_plates_found"]
    ocr_n = r["ocr_validated"]
    
    if yolo_n == 0:
        no_detections.append(r)
    elif ocr_n < yolo_n:
        rejected_detections.append(r)
    else:
        validated_detections.append(r)

print(f"\n--- REJECTED / PARTIALLY REJECTED PLATES ({len(rejected_detections)} images) ---")
for r in rejected_detections:
    file = r["file"]
    yolo_n = r["yolo_plates_found"]
    ocr_n = r["ocr_validated"]
    print(f"{file:<30} | {yolo_n:<10} | {ocr_n:<10} |")
    for det in r["detections"]:
        bbox = det["bbox"]
        conf = det["conf"]
        raw = det["ocr_raw"]
        enh = det["ocr_enhanced"]
        val = det["validated"]
        val_str = "VALIDATED" if val else "REJECTED"
        print(f"   - Box: {bbox}, Conf: {conf:.3f}, Raw: '{raw}', Enh: '{enh}' -> {val_str}")

print(f"\n--- NO YOLO DETECTIONS AT ALL ({len(no_detections)} images) ---")
# Show first 20 images without detections as a sample
for r in no_detections[:20]:
    print(f"{r['file']:<30} | 0          | 0          | No plate region detected by YOLO")
if len(no_detections) > 20:
    print(f"... and {len(no_detections) - 20} more images with 0 detections.")

print("\n=== SUMMARY ===")
print(f"Total images: {total_images}")
print(f"Fully Validated: {len(validated_detections)}")
print(f"Partially / Fully Rejected: {len(rejected_detections)}")
print(f"No YOLO Detections: {len(no_detections)}")
