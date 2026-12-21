import cv2
import numpy as np
import logging
import base64
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image

from .ela_generator import ELAGenerator
from .exif_analyzer import ExifAnalyzer

logger = logging.getLogger(__name__)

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
    Loads a promoted EfficientNet-B4 model only when explicitly enabled.
    """

    _cached_model = None
    _cached_model_available = False
    _cached_model_metadata: Dict[str, Any] = {}
    _cached_model_error: Optional[str] = None
    _model_checked = False
    _inference_transform = None

    def __init__(self):
        self.ela_gen = ELAGenerator(quality=90, scale=15.0)
        self.exif_analyzer = ExifAnalyzer()
        self.model = self._try_load_model()

    @classmethod
    def reset_cache(cls) -> None:
        cls._cached_model = None
        cls._cached_model_available = False
        cls._cached_model_metadata = {}
        cls._cached_model_error = None
        cls._model_checked = False
        cls._inference_transform = None

    @classmethod
    def get_runtime_status(cls) -> Dict[str, Any]:
        metadata = dict(cls._cached_model_metadata)
        return {
            "model_available": cls._cached_model_available,
            "model_loaded": cls._cached_model is not None,
            "model_enabled": cls._cached_model is not None,
            "load_error": cls._cached_model_error,
            "runtime_mode": (
                metadata.get("deployment_mode", "model_assist")
                if cls._cached_model is not None
                else "heuristic_only"
            ),
            **metadata,
        }

    def _load_sidecar_metadata(self, candidate: Path) -> Dict[str, Any]:
        sidecar_path = candidate.with_name(f"{candidate.name}.metadata.json")
        if not sidecar_path.exists():
            return {}
        try:
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except Exception as exc:
            logger.warning("Could not load fraud-model metadata sidecar at %s: %s", sidecar_path, exc)
            return {}

    def _candidate_metadata(self, candidate: Path, sidecar: Dict[str, Any]) -> Dict[str, Any]:
        metrics = sidecar.get("metrics", {}) if isinstance(sidecar.get("metrics"), dict) else {}
        external_eval = metrics.get("external_eval", {}) if isinstance(metrics.get("external_eval"), dict) else {}
        external_f1 = external_eval.get("f1")
        generalization_risk = "unknown"
        if isinstance(external_f1, (int, float)):
            if external_f1 < 0.5:
                generalization_risk = "high"
            elif external_f1 < 0.75:
                generalization_risk = "moderate"
            else:
                generalization_risk = "low"

        return {
            "source_path": str(candidate),
            "source_name": candidate.name,
            # Path separators differ on Windows; classify from path components.
            "promoted_model": len(candidate.parts) >= 2 and candidate.parts[-2].casefold() == "models",
            "model_name": sidecar.get("model_name", "efficientnet_b4"),
            "deployment_mode": sidecar.get("deployment_mode", "model_assist"),
            "promotion_status": sidecar.get("promotion_status", "experimental"),
            "enabled_by_default": bool(sidecar.get("enabled_by_default", False)),
            "notes": sidecar.get("notes", []),
            "metrics": metrics,
            "generalization_risk": sidecar.get("generalization_risk", generalization_risk),
            "source_run": sidecar.get("source_run"),
            "trained_on": sidecar.get("trained_on"),
        }

    def _try_load_model(self):
        if FraudDetector._model_checked:
            return FraudDetector._cached_model

        # Runtime model assets are stored with the backend, not at repository
        # root. Resolve from this module so the promoted checkpoint is found
        # consistently in direct and API usage.
        repo_root = Path(__file__).resolve().parents[2]
        backend_dir = repo_root / "backend"
        runs_dir = backend_dir / "runs"
        models_dir = backend_dir / "models"
        configured_path = os.getenv("FRAUD_DETECTOR_MODEL_PATH")
        if not configured_path:
            try:
                from app.config import settings
                configured_path = settings.FRAUD_DETECTOR_MODEL_PATH
            except Exception:
                configured_path = None
        candidates = [
            Path(configured_path).expanduser() if configured_path else models_dir / "efficientnet_b4_fraud.pt"
        ]

        allow_run_checkpoints = os.getenv("FRAUD_DETECTOR_ALLOW_RUN_CHECKPOINTS", "0") == "1"
        if allow_run_checkpoints:
            fraud_runs = runs_dir / "fraud_detection"
            if fraud_runs.exists():
                candidates.extend(sorted(fraud_runs.glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True))

        enable_override = os.getenv("FRAUD_DETECTOR_ENABLE_MODEL")

        for candidate in candidates:
            if not candidate.exists():
                continue

            sidecar = self._load_sidecar_metadata(candidate)
            FraudDetector._cached_model_available = True
            FraudDetector._cached_model_metadata = self._candidate_metadata(candidate, sidecar)

            enabled_by_default = bool(FraudDetector._cached_model_metadata.get("enabled_by_default", False))
            enable_model = enabled_by_default if enable_override is None else enable_override == "1"

            if not enable_model:
                logger.info("Fraud model candidate found at %s but runtime model usage is disabled", candidate)
                FraudDetector._model_checked = True
                return None

            if torch is None or models is None:
                FraudDetector._cached_model_error = "torchvision_unavailable"
                FraudDetector._model_checked = True
                return None

            try:
                model = None
                try:
                    model = torch.jit.load(str(candidate), map_location="cpu")
                except Exception:
                    # 🛡️ Sentinel: Enforce weights_only=True to prevent arbitrary code execution (CWE-502)
                    state = torch.load(str(candidate), map_location="cpu", weights_only=True)
                    if isinstance(state, dict):
                        state_dict = state.get("state_dict", state.get("model_state_dict", state))
                        class_to_idx = state.get("class_to_idx", {}) if isinstance(state.get("class_to_idx"), dict) else {}
                        tampered_class_idx = state.get("tampered_class_idx")
                        image_size = state.get("image_size", 380)
                        model = models.efficientnet_b4(weights=None)
                        num_ftrs = model.classifier[1].in_features
                        model.classifier[1] = torch.nn.Sequential(
                            torch.nn.Dropout(p=0.4, inplace=True),
                            torch.nn.Linear(num_ftrs, 2),
                        )
                        model.load_state_dict(state_dict, strict=False)
                        FraudDetector._cached_model_metadata = {
                            **FraudDetector._cached_model_metadata,
                            "class_to_idx": class_to_idx,
                            "tampered_class_idx": tampered_class_idx if tampered_class_idx is not None else class_to_idx.get("tampered", 1),
                            "image_size": int(image_size) if image_size else 380,
                        }
                if model is not None:
                    model.eval()
                    logger.info("Loaded Fraud CNN model from %s", candidate)
                    FraudDetector._cached_model = model
                    FraudDetector._cached_model_error = None
                    FraudDetector._inference_transform = None
                    FraudDetector._model_checked = True
                    return model
            except Exception as exc:
                FraudDetector._cached_model_error = str(exc)
                logger.warning("Could not load fraud model at %s: %s", candidate, exc)

        expected_path = candidates[0]
        logger.warning(
            "M1 trained fraud checkpoint is unavailable (checked %s). Using ELA/EXIF review indicators only. "
            "To enable a verified checkpoint, provide FRAUD_DETECTOR_MODEL_PATH or place "
            "efficientnet_b4_fraud.pt in backend/models.",
            expected_path,
        )
        FraudDetector._cached_model = None
        FraudDetector._cached_model_available = False
        FraudDetector._cached_model_metadata = {}
        FraudDetector._cached_model_metadata = {
            "expected_model_path": str(expected_path),
            "model_available": False,
            "fallback_active": True,
        }
        FraudDetector._cached_model_error = None
        FraudDetector._inference_transform = None
        FraudDetector._model_checked = True
        return None

    def _image_to_b64(self, img: np.ndarray, fmt: str = ".jpg", quality: int = 75, max_width: int = 640) -> str:
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / w
            img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(fmt, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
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
            image_size = int(FraudDetector._cached_model_metadata.get("image_size", 380))
            if FraudDetector._inference_transform is None:
                FraudDetector._inference_transform = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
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
                tampered_class_idx = int(FraudDetector._cached_model_metadata.get("tampered_class_idx", -1))
                if output.ndim == 0:
                    probability = torch.sigmoid(output).item()
                elif output.shape[-1] == 1:
                    probability = torch.sigmoid(output.squeeze()).item()
                else:
                    probabilities = torch.softmax(output, dim=-1)[0]
                    if 0 <= tampered_class_idx < probabilities.shape[-1]:
                        probability = probabilities[tampered_class_idx].item()
                    else:
                        probability = probabilities[-1].item()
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
        if image is None or image.size == 0:
            raise ValueError("Image is empty")

        if image_bytes is None:
            ok, img_encoded = cv2.imencode(".jpg", image)
            if not ok:
                raise ValueError("Could not encode image bytes for M1 analysis")
            image_bytes = img_encoded.tobytes()

        result: Dict[str, Any] = {"analysis_version": "m1-heuristic-v2"}

        exif_result = self.exif_analyzer.analyze(image_bytes)
        result["exif_valid"] = exif_result["is_valid"]
        result["exif_anomalies"] = exif_result["anomalies"]
        result["exif_warnings"] = exif_result["warnings"]
        result["metadata"] = exif_result["metadata"]
        result["metadata_signals"] = exif_result["signals"]

        ela_img = self.ela_gen.generate_ela(image)
        ela_features = self.ela_gen.extract_features(image, ela_img)
        ela_score = self._score_ela_features(ela_features)
        heuristic_score = 0.05 + (0.45 * ela_score)
        result["ela_image_b64"] = self._image_to_b64(ela_img)
        result["ela_features"] = {key: round(value, 4) for key, value in ela_features.items()}

        runtime_status = self.get_runtime_status()
        result["model_runtime"] = runtime_status

        used_model_score = False
        model_score = None
        if self.model is not None:
            model_score = self._infer_model_score(image)
            if model_score is not None:
                deployment_mode = runtime_status.get("deployment_mode", "model_assist")
                if deployment_mode == "model_only":
                    score = (0.8 * model_score) + (0.15 * ela_score)
                    method = "efficientnet_b4_model_only"
                else:
                    assist_weight = 0.20 if exif_result["signals"]["has_exif"] else 0.08
                    score = heuristic_score + (assist_weight * (model_score - 0.5))
                    if model_score > 0.9 and ela_score > 0.35:
                        score += 0.08
                    method = "efficientnet_b4_model_assist"
                used_model_score = True
            else:
                score = heuristic_score
                method = "ela_heuristic_model_fallback"
        else:
            score = heuristic_score
            method = "ela_heuristic_available_but_disabled" if runtime_status["model_available"] else "ela_heuristic"

        metadata_risk = self._metadata_risk(exif_result)
        score = float(np.clip(score + (0.50 * metadata_risk), 0.0, 1.0))
        if metadata_risk == 0.0 and not used_model_score:
            score = min(score, 0.39)
        if used_model_score:
            result["analysis_version"] = "m1-efficientnet-assist-v1"

        # Keep the legacy numeric field for API compatibility, but mark it as
        # an uncalibrated review index. ELA/EXIF and the optional model have
        # not been validated well enough to support a fraud probability or a
        # categorical fraud finding.
        result["fraud_score"] = round(score, 3)
        result["fraud_probability"] = None
        result["score_semantics"] = "uncalibrated_review_index"
        result["method"] = method
        result["evidence_quality"] = "limited" if exif_result["signals"]["metadata_stripped"] else "standard"
        result["decision_policy"] = (
            "model_assist_with_metadata_guardrails"
            if used_model_score
            else "heuristic_default_with_metadata_guardrails"
        )
        result["decision_factors"] = {
            "heuristic_score": round(heuristic_score, 3),
            "ela_score": round(ela_score, 3),
            "model_score": round(model_score, 3) if model_score is not None else None,
            "metadata_risk": round(metadata_risk, 3),
        }

        result["fraud_type"] = "manual_review_indicators"

        logger.info(
            "M1 analysis complete: score=%.3f type=%s method=%s heuristic=%.3f model=%s metadata_risk=%.3f",
            result["fraud_score"],
            result["fraud_type"],
            method,
            heuristic_score,
            model_score,
            metadata_risk,
        )
        return result
