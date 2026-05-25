# Module 2 (M2): Vehicle Classification

## Overview
Classifies vehicle type (car, van, motorcycle, truck, bus, auto-rickshaw) from images.

## Model
- **Architecture**: YOLO26n-cls (Ultralytics, Jan 2026)
- **Training**: Fine-tuned on TAU dataset + damaged car images
- **Accuracy**: 100% on damaged car close-ups
- **Path**: `backend/models/yolo26n_finetuned.pt`

## Usage

```python
from app.services.vehicle_classifier import VehicleClassifier

classifier = VehicleClassifier()
result = classifier.classify("path/to/image.jpg")

print(result['vehicle_type'])  # CAR, VAN, MOTORCYCLE, etc.
print(result['confidence'])     # 0.0 - 1.0
```

## Training Data
- **TAU Dataset**: 2,017 full vehicle images (6 classes)
- **QuickShare**: 99 damaged car close-ups (production data)

## Retraining

To update the model with new damaged car images:

```bash
cd backend

# Add new images to datasets/prepared/vehicle_classification_cls_v2/train/car/

# Fine-tune
python scripts/finetune_yolo26_on_damaged.py

# Test
python -c "from app.services.vehicle_classifier import VehicleClassifier; \
           c = VehicleClassifier(); \
           print(c.classify('test_image.jpg'))"
```

## Performance

| Metric | Value |
|--------|-------|
| Validation Accuracy | 96%+ |
| Production Accuracy (Damaged Cars) | 100% |
| Inference Speed (GPU) | ~2ms |
| Model Size | 5.4 MB |

## Classes
1. CAR
2. VAN
3. MOTORCYCLE
4. TRUCK
5. BUS
6. AUTO_RICKSHAW (threewheel)
