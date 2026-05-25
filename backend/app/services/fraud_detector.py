import cv2
import numpy as np
import logging
import base64
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image

from app.services.ela_generator import ELAGenerator
from app.services.exif_analyzer import ExifAnalyzer

logger = logging.getLogger(__name__)

# To support EfficientNet when trained
try:
    import torch
    from torchvision import models, transforms
except ImportError:
    torch = None
    models = None
    transforms = None

class FraudDetector:
    """
    M1 Fraud Detection Module orchestrator.
    Executes EXIF analysis and ELA generation.
    Checks for the trained EfficientNet-B4 model; falls back to heuristic scoring if missing.
    """
    _cached_model = None
    _model_checked = False
    _inference_transform = None
    
    def __init__(self):
        self.ela_gen = ELAGenerator(quality=90, scale=15.0)
        self.exif_analyzer = ExifAnalyzer()
        self.model = self._try_load_model()
        
    def _try_load_model(self):
        """Attempts to load a trained PyTorch model for fraud classification."""
        if FraudDetector._model_checked:
            return FraudDetector._cached_model

        if torch is None or models is None:
            FraudDetector._model_checked = True
            return None
            
        RUNS_DIR = Path(__file__).parent.parent.parent / "runs"
        fraud_runs = RUNS_DIR / "fraud_detection"
        candidates = []
        
        if fraud_runs.exists():
            run_candidates = sorted(fraud_runs.glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            candidates.extend(run_candidates)
            
        MODELS_DIR = Path(__file__).parent.parent.parent / "models"
        candidates.extend([MODELS_DIR / "efficientnet_b4_fraud.pt"])
        
        for candidate in candidates:
            if candidate.exists():
                try:
                    model = None
                    try:
                        model = torch.jit.load(str(candidate), map_location="cpu")
                    except Exception:
                        state = torch.load(str(candidate), map_location="cpu")
                        if isinstance(state, dict):
                            state_dict = state.get("state_dict", state.get("model_state_dict", state))
                            model = models.efficientnet_b4(weights=None)
                            num_ftrs = model.classifier[1].in_features
                            model.classifier[1] = torch.nn.Sequential(
                                torch.nn.Dropout(p=0.4, inplace=True),
                                torch.nn.Linear(num_ftrs, 2),
                            )
                            model.load_state_dict(state_dict, strict=False)
                    if model:
                        model.eval()
                        logger.info(f"Loaded Fraud CNN model from {candidate}")
                        FraudDetector._cached_model = model
                        FraudDetector._model_checked = True
                        return model
                except Exception as e:
                    logger.warning(f"Could not load fraud model at {candidate}: {e}")
                    
        logger.warning("No trained EfficientNet-B4 fraud model found. Using ELA/EXIF heuristic fallback.")
        FraudDetector._cached_model = None
        FraudDetector._model_checked = True
        return None

    def _image_to_b64(self, img: np.ndarray, fmt: str = ".jpg") -> str:
        ok, buf = cv2.imencode(fmt, img)
        if not ok:
            return ""
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def _score_ela_features(self, features: Dict[str, float]) -> float:
        raw = (
            0.30 * min(features["ela_std"] / 25.0, 1.0) +
            0.20 * min(features["ela_p99"] / 90.0, 1.0) +
            0.35 * min(features["hotspot_non_edge_ratio"] / 0.015, 1.0) +
            0.15 * min(features["smooth_region_mean"] / 18.0, 1.0)
        )
        penalized = raw - (0.25 * min(features["hotspot_edge_overlap"], 1.0))
        return float(np.clip(penalized, 0.0, 1.0))

    def _infer_model_score(self, image: np.ndarray) -> Optional[float]:
        if self.model is None or torch is None or transforms is None:
            return None

        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            if FraudDetector._inference_transform is None:
                FraudDetector._inference_transform = transforms.Compose([
                    transforms.Resize((380, 380)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ])
            input_tensor = FraudDetector._inference_transform(pil_image).unsqueeze(0)
            with torch.no_grad():
                output = self.model(input_tensor)
                if isinstance(output, (list, tuple)):
                    output = output[0]
                if hasattr(output, "logits"):
                    output = output.logits
                if not isinstance(output, torch.Tensor):
                    return None
                if output.ndim == 0:
                    probability = torch.sigmoid(output).item()
                elif output.shape[-1] == 1:
                    probability = torch.sigmoid(output.squeeze()).item()
                else:
                    probability = torch.softmax(output, dim=-1)[0, -1].item()
            return float(np.clip(probability, 0.0, 1.0))
        except Exception as exc:
            logger.warning("Fraud model inference failed, falling back to heuristics: %s", exc)
            return None

    def _metadata_risk(self, exif_result: Dict[str, Any]) -> float:
        signals = exif_result["signals"]
        risk = 0.0
        if signals["edited_with_software"]:
            risk += 0.65
        if signals["parse_error"]:
            risk += 0.25
        if signals["has_exif"] and not signals["datetime_present"]:
            risk += 0.03
        if signals["metadata_stripped"]:
            risk += 0.02
        return float(np.clip(risk, 0.0, 1.0))

    def analyze(self, image: np.ndarray, image_bytes: Optional[bytes]) -> Dict[str, Any]:
        """
        Run deepfake/tamper and EXIF analysis on the image.
        Returns the structured fraud analysis result.
        """
        if image is None or image.size == 0:
            raise ValueError("Image is empty")

        if image_bytes is None:
            ok, img_encoded = cv2.imencode(".jpg", image)
            if not ok:
                raise ValueError("Could not encode image bytes for M1 analysis")
            image_bytes = img_encoded.tobytes()

        result: Dict[str, Any] = {"analysis_version": "m1-heuristic-v2"}
        
        # 1. EXIF Analysis
        exif_result = self.exif_analyzer.analyze(image_bytes)
        result["exif_valid"] = exif_result["is_valid"]
        result["exif_anomalies"] = exif_result["anomalies"]
        result["exif_warnings"] = exif_result["warnings"]
        result["metadata"] = exif_result["metadata"]
        result["metadata_signals"] = exif_result["signals"]
        
        # 2. ELA Generation (used for both heuristic and model)
        ela_img = self.ela_gen.generate_ela(image)
        ela_features = self.ela_gen.extract_features(image, ela_img)
        result["ela_image_b64"] = self._image_to_b64(ela_img)
        result["ela_features"] = {key: round(value, 4) for key, value in ela_features.items()}
        
        # 3. Fraud Scoring
        used_model_score = False
        if self.model is not None:
            model_score = self._infer_model_score(image)
            if model_score is not None:
                ela_score = self._score_ela_features(ela_features)
                score = (0.7 * model_score) + (0.2 * ela_score)
                method = "efficientnet_b4"
                used_model_score = True
            else:
                ela_score = self._score_ela_features(ela_features)
                score = 0.05 + (0.45 * ela_score)
                method = "ela_heuristic_model_fallback"
        else:
            ela_score = self._score_ela_features(ela_features)
            score = 0.05 + (0.45 * ela_score)
            method = "ela_heuristic"

        metadata_risk = self._metadata_risk(exif_result)
        score = score + (0.50 * metadata_risk)
        if metadata_risk == 0.0 and not used_model_score:
            score = min(score, 0.39)

        result["fraud_score"] = round(score, 3)
        result["method"] = method
        result["evidence_quality"] = (
            "limited" if exif_result["signals"]["metadata_stripped"] else "standard"
        )
        result["decision_factors"] = {
            "ela_score": round(ela_score, 3),
            "metadata_risk": round(metadata_risk, 3),
        }
        
        # Threshold logic
        if score > 0.7:
            result["fraud_type"] = "high_probability_tampering"
        elif score > 0.45 or result["exif_anomalies"]:
            result["fraud_type"] = "suspicious"
        else:
            result["fraud_type"] = "none"

        logger.info(
            "M1 analysis complete: score=%.3f type=%s ela_score=%.3f metadata_risk=%.3f",
            result["fraud_score"],
            result["fraud_type"],
            ela_score,
            metadata_risk,
        )
            
        return result
