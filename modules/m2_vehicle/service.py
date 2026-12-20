"""Vehicle-category classification service for M2.

The checkpoint predicts only its trained categories. Unknown labels and
low-confidence outputs are explicit and must remain reviewable downstream.
"""
import torch
import logging
from pathlib import Path
from typing import Optional, Dict
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Vehicle type mapping from model class names → internal type code.
# Covers both the trained TAU 6-class model (bus, car, motorbike, threewheel,
# truck, van) and legacy/HF model class names.
VEHICLE_TYPE_MAPPING = {
    # Trained model classes (vehicle_classification_cls)
    "bus":          "BUS",
    "car":          "CAR",
    "motorbike":    "MOTORCYCLE",
    "threewheel":   "AUTO_RICKSHAW",
    "truck":        "TRUCK",
    "van":          "VAN",
    # HuggingFace / alternative model class names
    "Auto Rickshaws": "AUTO_RICKSHAW",
    "Bikes":          "BIKE",
    "Cars":           "CAR",
    "Motorcycles":    "MOTORCYCLE",
    "Planes":         "PLANE",
    "Ships":          "SHIP",
    "Trains":         "TRAIN",
    # Possible COCO-style names
    "motorcycle":   "MOTORCYCLE",
    "bicycle":      "BIKE",
    "auto_rickshaw": "AUTO_RICKSHAW",
    "minivan":      "VAN",
    "pickup":       "TRUCK",
    "sedan":        "CAR",
    "hatchback":    "CAR",
    "suv":          "CAR",
}

# Reverse mapping for display
VEHICLE_TYPE_DISPLAY = {
    "AUTO_RICKSHAW": "Auto Rickshaw",
    "BIKE": "Bike",
    "CAR": "Car",
    "MOTORCYCLE": "Motorcycle",
    "PLANE": "Plane",
    "SHIP": "Ship",
    "TRAIN": "Train",
    # Legacy types
    "BUS": "Bus",
    "TRUCK": "Truck",
    "VAN": "Van"
}


class VehicleClassifier:
    """Classify a vehicle category using the configured local checkpoint."""

    def __init__(self, model_path: str = "backend/models/yolo26n_finetuned.pt"):
        requested_path = Path(model_path).expanduser()
        if requested_path.is_absolute():
            self.model_path = requested_path
        else:
            repo_root = Path(__file__).resolve().parents[2]
            self.model_path = (repo_root / requested_path).resolve()

        logger.info(f"Vehicle classifier model path: {self.model_path.absolute()}")
        self.model = self._load_model()

    def _load_model(self) -> YOLO:
        """Load trained vehicle classification model"""
        try:
            logger.info(f"Attempting to load vehicle classifier from: {self.model_path}")
            logger.info(f"Model path exists: {self.model_path.exists()}")
            logger.info(f"Model path absolute: {self.model_path.absolute()}")

            # 🛡️ Sentinel: Removed insecure torch.load monkey-patch to enforce weights_only=True (CWE-502)

            # Check for trained model
            if self.model_path.exists():
                logger.info(f"Loading trained vehicle classifier: {self.model_path}")
                model = YOLO(str(self.model_path))
                logger.info("Vehicle classifier loaded successfully")
            else:
                logger.error(f"Trained vehicle classifier not found at {self.model_path}")
                logger.error(f"Absolute path checked: {self.model_path.absolute()}")
                logger.warning("Vehicle classification will not be available")
                model = None

            return model
        except Exception as e:
            logger.error(f"Failed to load vehicle classifier: {e}", exc_info=True)
            return None

    def classify(self, image_path: str, confidence_threshold: float = 0.30, parts_context: Optional[list] = None) -> Optional[Dict]:
        """
        Classify vehicle type from image with domain-aware corrections.

        Args:
            image_path: Path to image file
            confidence_threshold: Minimum confidence for a "high-confidence" result
            parts_context: Optional list of detected parts from M3 for context-aware classification

        Returns:
            Dict with vehicle_type, confidence, raw_class, low_confidence flag, correction_applied.
            Returns None only if no probability output at all.
        """
        if self.model is None:
            logger.warning("Vehicle classifier not available")
            return None

        try:
            results = self.model(image_path, verbose=False)

            if not results or len(results) == 0:
                logger.warning(f"No classification results for {image_path}")
                return None

            result = results[0]

            if hasattr(result, 'probs') and result.probs is not None:
                top_class_idx = int(result.probs.top1)
                confidence = float(result.probs.top1conf)

                # Get class name from model
                if hasattr(self.model, 'names'):
                    raw_class = self.model.names[top_class_idx]
                else:
                    raw_class = f"class_{top_class_idx}"

                original_class = raw_class
                correction_applied = False
                correction_reason = None

                is_low_confidence = confidence < confidence_threshold
                if is_low_confidence and not correction_applied:
                    logger.warning(
                        f"Low confidence ({confidence:.2f}) for vehicle "
                        f"classification of {image_path} — using best guess"
                    )

                # Unknown model labels must not silently enter a car-specific
                # downstream path.
                normalized_class = str(raw_class).strip().lower()
                vehicle_type = VEHICLE_TYPE_MAPPING.get(
                    raw_class,
                    next(
                        (value for key, value in VEHICLE_TYPE_MAPPING.items()
                         if str(key).strip().lower() == normalized_class),
                        "UNKNOWN",
                    ),
                )

                logger.info(
                    f"Classified vehicle: {vehicle_type} "
                    f"(confidence: {confidence:.2f}, low={is_low_confidence}, "
                    f"corrected={correction_applied})"
                )

                return {
                    "vehicle_type": vehicle_type,
                    "confidence": confidence,
                    "raw_class": raw_class,
                    "original_class": original_class,
                    "display_name": VEHICLE_TYPE_DISPLAY.get(vehicle_type, vehicle_type),
                    "low_confidence": is_low_confidence,
                    "needs_review": is_low_confidence or vehicle_type == "UNKNOWN",
                    "correction_applied": correction_applied,
                    "correction_reason": correction_reason,
                }
            else:
                logger.warning("No probability data in classification result")
                return None

        except Exception as e:
            logger.error(f"Vehicle classification failed: {e}")
            return None

    def is_available(self) -> bool:
        """Check if vehicle classifier is available"""
        return self.model is not None
