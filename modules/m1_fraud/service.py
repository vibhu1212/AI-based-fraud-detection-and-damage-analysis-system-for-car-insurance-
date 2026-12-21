import cv2
import numpy as np
import logging
import base64
import os
from pathlib import Path
from typing import Dict, Any, Optional
from .ela_generator import ELAGenerator
from .exif_analyzer import ExifAnalyzer

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None


class FraudDetector:
    """
    M1 Fraud Detection Module orchestrator.
    Executes EXIF analysis and ELA generation.
    Runs NGIML pixel-level manipulation localization as an advisory M1 signal.
    """

    _cached_model = None
    _cached_model_available = False
    _cached_model_metadata: Dict[str, Any] = {}
    _cached_model_error: Optional[str] = None
    _model_checked = False
    _model_device = None
    _model_info: Dict[str, Any] = {}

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
        cls._model_device = None
        cls._model_info = {}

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

    def _try_load_model(self):
        if FraudDetector._model_checked:
            return FraudDetector._cached_model
        repo_root = Path(__file__).resolve().parents[2]
        configured_path = os.getenv("FRAUD_DETECTOR_MODEL_PATH")
        if not configured_path:
            try:
                from app.config import settings
                configured_path = settings.FRAUD_DETECTOR_MODEL_PATH
            except Exception:
                configured_path = None
        candidate = (
            Path(configured_path).expanduser()
            if configured_path
            else repo_root / "backend" / "models" / "ngiml_casia2_effnet.pt"
        )
        metadata = {
            "source_path": str(candidate),
            "model_name": "NGIML CASIA2 EfficientNet",
            "model_version": "CASIA2-EffNet-42",
            "task": "image_manipulation_localization",
            "trained_on": "CASIA v2 (upstream model-card claim)",
            "deployment_mode": "model_assist",
            "promotion_status": "experimental_vehicle_domain_unvalidated",
            "enabled_by_default": True,
            "score_semantics": "pixel_localization_response_summary_not_probability",
        }
        if candidate.is_file():
            try:
                with candidate.open("rb") as stream:
                    is_lfs_pointer = stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1")
            except OSError:
                is_lfs_pointer = False
            if is_lfs_pointer:
                logger.warning("M1 NGIML path contains a Git LFS pointer, not model bytes: %s", candidate)
                FraudDetector._cached_model_error = "git_lfs_pointer_only"
                FraudDetector._cached_model_metadata = {
                    **metadata, "fallback_active": True, "expected_model_path": str(candidate),
                }
                FraudDetector._cached_model_available = False
                FraudDetector._model_checked = True
                return None
        if not candidate.is_file():
            logger.warning("M1 NGIML checkpoint missing at %s; using ELA/EXIF indicators", candidate)
            FraudDetector._cached_model_metadata = {**metadata, "fallback_active": True, "expected_model_path": str(candidate)}
            FraudDetector._cached_model_available = False
            FraudDetector._model_checked = True
            return None
        if torch is None:
            FraudDetector._cached_model_error = "pytorch_unavailable"
            FraudDetector._cached_model_metadata = {**metadata, "fallback_active": True}
            FraudDetector._model_checked = True
            return None

        try:
            from ._ngiml_src.runtime import load_model_from_checkpoint

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, device, info = load_model_from_checkpoint(candidate, device=device)
            if info.get("missing_keys", 0) or info.get("unexpected_keys", 0) or info.get("skipped_mismatched_keys", 0):
                raise RuntimeError(f"Checkpoint key mismatch: {info}")
            FraudDetector._cached_model = model
            FraudDetector._model_device = device
            FraudDetector._model_info = info
            FraudDetector._cached_model_available = True
            FraudDetector._cached_model_metadata = {
                **metadata,
                "fallback_active": False,
                "checkpoint_info": {
                    "epoch": info.get("epoch"),
                    "input_size": info.get("input_size"),
                    "default_threshold": info.get("default_threshold"),
                },
            }
            FraudDetector._cached_model_error = None
            logger.info("Loaded NGIML M1 manipulation-localization model on %s from %s", device, candidate)
        except Exception as exc:
            FraudDetector._cached_model = None
            FraudDetector._model_device = None
            FraudDetector._cached_model_error = str(exc)
            FraudDetector._cached_model_available = False
            FraudDetector._cached_model_metadata = {**metadata, "fallback_active": True}
            logger.exception("Could not load M1 NGIML model at %s", candidate)
        FraudDetector._model_checked = True
        return FraudDetector._cached_model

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

    def _infer_manipulation_evidence(self, image: np.ndarray) -> Optional[Dict[str, float]]:
        if self.model is None or torch is None or FraudDetector._model_device is None:
            return None

        try:
            from ._ngiml_src.runtime import (
                finalize_probability_for_inference_mode,
                predict_probability_map,
                prepare_image_for_inference_mode,
            )

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.0)
            crop_size = int(FraudDetector._model_info.get("input_size", 448))
            prepared, transform = prepare_image_for_inference_mode(image_tensor, crop_size)
            probability_map = predict_probability_map(self.model, prepared, FraudDetector._model_device, "imagenet")
            probability_map, _ = finalize_probability_for_inference_mode(probability_map, transform)
            threshold = float(FraudDetector._model_info.get("default_threshold", 0.5))
            return {
                "response_mean": float(probability_map.mean().item()),
                "response_max": float(probability_map.max().item()),
                "high_response_fraction": float((probability_map >= threshold).float().mean().item()),
                "response_threshold": threshold,
            }
        except Exception as exc:
            logger.warning("M1 manipulation-localization inference failed; using ELA/EXIF indicators: %s", exc)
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

        result: Dict[str, Any] = {"analysis_version": "m1-ngiml-review-v1"}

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
        model_evidence = None
        if self.model is not None:
            model_evidence = self._infer_manipulation_evidence(image)
            if model_evidence is not None:
                # This is a review index composed from weak image-level
                # heuristics and the fraction of pixels with high localization
                # response. It is deliberately not a calibrated probability.
                score = (0.75 * heuristic_score) + (0.25 * model_evidence["high_response_fraction"])
                method = "ngiml_localization_plus_ela_exif_review_index"
                used_model_score = True
            else:
                score = heuristic_score
                method = "ela_exif_heuristic_ngiml_inference_fallback"
        else:
            score = heuristic_score
            method = "ela_heuristic_available_but_disabled" if runtime_status["model_available"] else "ela_heuristic"

        metadata_risk = self._metadata_risk(exif_result)
        score = float(np.clip(score + (0.50 * metadata_risk), 0.0, 1.0))
        if metadata_risk == 0.0 and not used_model_score:
            score = min(score, 0.39)
        if used_model_score:
            result["analysis_version"] = "m1-ngiml-review-v1"
            result["manipulation_localization"] = model_evidence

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
            "model_signal": (
                round(model_evidence["high_response_fraction"], 3)
                if model_evidence is not None else None
            ),
            "metadata_risk": round(metadata_risk, 3),
        }

        result["fraud_type"] = "manual_review_indicators"

        logger.info(
            "M1 analysis complete: score=%.3f type=%s method=%s heuristic=%.3f model=%s metadata_risk=%.3f",
            result["fraud_score"],
            result["fraud_type"],
            method,
            heuristic_score,
            model_evidence["high_response_fraction"] if model_evidence else None,
            metadata_risk,
        )
        return result
