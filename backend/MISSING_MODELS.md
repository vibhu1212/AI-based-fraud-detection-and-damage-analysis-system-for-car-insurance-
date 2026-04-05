# Missing PII Detection Models

## Issue

The following optional models for M0 (PII Masking) are missing:
- `yolo11n_face.pt` - Face detection model
- `yolo11m_plates.pt` - License plate detection model

These models were removed during codebase cleanup.

## Impact

**Current Status**: M0 works but skips PII detection
- ✅ Quality gate validation works
- ❌ Face detection disabled
- ❌ License plate detection disabled
- ⚠️ Images are processed without PII masking

**This is acceptable for development but NOT for production.**

## Solutions

### Option 1: Download Pre-trained Models (Recommended)

These models need to be obtained from:

1. **Face Detection Model** (`yolo11n_face.pt`)
   - Source: YOLO11 face detection weights
   - Download from: Ultralytics Hub or train custom model
   - Size: ~6-10 MB
   - Place in: `backend/models/yolo11n_face.pt`

2. **License Plate Detection Model** (`yolo11m_plates.pt`)
   - Source: YOLO11 license plate detection weights
   - Download from: Ultralytics Hub or train custom model
   - Size: ~40-50 MB
   - Place in: `backend/models/yolo11m_plates.pt`

### Option 2: Use Alternative Models

If YOLO11 models are not available, you can use YOLO8 models:

```bash
# Download YOLOv8 models (if available)
cd backend/models

# Face detection (YOLOv8n)
# wget https://github.com/akanametov/yolov8-face/releases/download/v0.0.0/yolov8n-face.pt
# mv yolov8n-face.pt yolo11n_face.pt

# License plate detection (YOLOv8m)
# wget <plate-detection-model-url>
# mv <downloaded-model> yolo11m_plates.pt
```

### Option 3: Train Custom Models

If pre-trained models are not available, train custom models:

#### Face Detection Training

```bash
cd backend

# Download face detection dataset (e.g., WIDER FACE)
# Train YOLO11n on face detection
yolo train model=yolo11n.pt data=face_dataset.yaml epochs=50 imgsz=640

# Copy trained model
cp runs/detect/train/weights/best.pt models/yolo11n_face.pt
```

#### License Plate Training

```bash
cd backend

# Download license plate dataset (e.g., Indian plates dataset)
# Train YOLO11m on plate detection
yolo train model=yolo11m.pt data=plates_dataset.yaml epochs=50 imgsz=640

# Copy trained model
cp runs/detect/train/weights/best.pt models/yolo11m_plates.pt
```

### Option 4: Disable PII Masking (Development Only)

For development/testing, you can disable PII masking:

```python
# In backend/app/services/pii_masker.py
# The code already handles missing models gracefully

# Or skip M0 in pipeline
result = orchestrator.run(
    image=image,
    modules=["M2", "M3", "M4", "M5", "M6", "M7"]  # Skip M0
)
```

## Temporary Workaround

The code has been updated to handle missing models gracefully:
- M0 will log informational messages (not errors)
- Pipeline continues without PII masking
- Quality gate validation still works

**This is acceptable for development but should be fixed before production deployment.**

## Verification

After adding models, verify they load correctly:

```bash
cd backend
python -c "
from app.services.pii_masker import _load_face_model, _load_plate_model
face = _load_face_model()
plate = _load_plate_model()
print(f'Face model: {\"✓ Loaded\" if face else \"✗ Missing\"}')
print(f'Plate model: {\"✓ Loaded\" if plate else \"✗ Missing\"}')
"
```

Expected output:
```
✓ Face detection model loaded
✓ Plate detection model loaded: yolo11m_plates.pt
Face model: ✓ Loaded
Plate model: ✓ Loaded
```

## Production Requirements

Before deploying to production:

1. ✅ Obtain or train face detection model
2. ✅ Obtain or train license plate detection model
3. ✅ Test PII masking on sample images
4. ✅ Verify GDPR/privacy compliance
5. ✅ Document model sources and licenses

## Current Models Status

```
✅ yolo11n_vehicle.pt (9.5 MB) - Vehicle detection (M2)
✅ yolo11m_parts_seg.pt (128.8 MB) - Part segmentation (M3)
✅ yolo11m_damage_reverend.pt (38.6 MB) - Damage detection (M4)
❌ yolo11n_face.pt - Face detection (M0) - MISSING
❌ yolo11m_plates.pt - License plate detection (M0) - MISSING
```

## Next Steps

1. **Immediate**: Continue development without PII masking (acceptable)
2. **Short-term**: Download or train face/plate models
3. **Long-term**: Integrate with production PII detection service

## Notes

- PII masking is optional for insurance claims (no personal data in car photos typically)
- Face detection is mainly for driver photos (if included)
- License plate detection is important for privacy compliance
- Consider using cloud-based PII detection services (AWS Rekognition, Google Vision) as alternative
