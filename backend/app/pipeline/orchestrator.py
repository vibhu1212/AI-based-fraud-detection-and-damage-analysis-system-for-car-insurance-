"""
Pipeline Orchestrator — Chains modules sequentially with error handling.

Execution order: M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7
"""
import cv2
import numpy as np
import logging
import time
import tempfile
import base64
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, cast

# Ensure backend root is in sys.path so 'app.services...' imports work regardless of working directory
_backend_root = Path(__file__).resolve().parent.parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Orchestrates the full damage analysis pipeline.
    Each module runs sequentially; output from one feeds into the next.
    Gracefully handles module failures — pipeline continues with available data.
    """

    PIPELINE_VERSION = "1.0.0"

    MODULE_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    MODULE_DEPENDENCIES = {
        "M0": [],
        "M1": [],  # M1 uses original bytes; M0 redaction must not alter its evidence.
        "M2": [],
        "M3": ["M2"],
        "M4": ["M2", "M3"],
        "M5": ["M2", "M3", "M4"],
        # Cost and report stages can operate without the optional, expensive
        # depth model. M5 runs only when the caller explicitly requests it.
        "M6": ["M2", "M3", "M4"],
        "M7": ["M0", "M1", "M2", "M3", "M4", "M6"],
    }

    # M5 downloads/loads a large external depth model and is opt-in so the
    # standard claim draft stays usable on CPU-only machines and offline.
    DEFAULT_MODULES = ["M0", "M1", "M2", "M3", "M4", "M6", "M7"]
    FAST_TRACK_MODULES = DEFAULT_MODULES

    @classmethod
    def expand_module_dependencies(cls, requested: List[str]) -> List[str]:
        """Return requested modules plus transitive prerequisites in pipeline order."""
        selected = {str(module_id).upper() for module_id in requested}
        unknown = selected - set(cls.MODULE_ORDER)
        if unknown:
            raise ValueError(f"Unknown pipeline module(s): {', '.join(sorted(unknown))}")
        pending = list(selected)
        while pending:
            module_id = pending.pop()
            for dependency in cls.MODULE_DEPENDENCIES[module_id]:
                if dependency not in selected:
                    selected.add(dependency)
                    pending.append(dependency)
        return [module_id for module_id in cls.MODULE_ORDER if module_id in selected]

    def __init__(self):
        # Lazy-load module dependencies to avoid circular imports
        self._m0_quality = None
        self._m0_pii = None
        self._m2_classifier = None
        self._m3_segmenter = None
        self._m4_analyzer = None
        self._m6_estimator = None
        self._m7_reporter = None

    @staticmethod
    def _vehicle_allows_car_damage_analysis(vehicle_result: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
        """Gate car-specific M3/M4 models on a reviewable M2 car result."""
        if not isinstance(vehicle_result, dict):
            return False, "Vehicle classification is unavailable."
        if vehicle_result.get("vehicle_type") != "CAR":
            return False, "M3/M4 car-specific analysis requires a CAR classification."
        if vehicle_result.get("needs_review"):
            return False, "Vehicle classification requires human review."
        return True, ""

    def run(
        self,
        image: np.ndarray,
        image_bytes: Optional[bytes] = None,
        modules: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run the full pipeline on a single image.

        Args:
            image: BGR image (numpy array)
            image_bytes: Original encoded image bytes when available
            modules: Optional list of module IDs to run (default: all)
            config: Optional configuration overrides

        Returns:
            Unified pipeline result dict
        """
        start_time = time.time()
        requested_modules = list(modules or self.DEFAULT_MODULES)
        modules = self.expand_module_dependencies(requested_modules)
        config = config or {}

        result: Dict[str, Any] = {
            "pipeline_version": self.PIPELINE_VERSION,
            "modules_executed": [],
            "modules_skipped": [],
            "modules_failed": [],
            "errors": [],
            "modules_requested": requested_modules,
            "modules_auto_added": [module_id for module_id in modules if module_id not in requested_modules],
        }

        original_image = image.copy()
        original_bytes = image_bytes

        # Module outputs accumulate here
        context: Dict[str, Any] = {}

        # ============================================================
        # M0 — Quality Gate + PII Masking
        # ============================================================
        if "M0" in modules:
            try:
                logger.info("[Pipeline] Running M0: Quality Gate + PII Masking")
                m0_start = time.time()

                from app.services.quality_gate_enhanced import EnhancedQualityGateValidator
                from app.services.pii_masker import redact, image_to_b64

                validator = EnhancedQualityGateValidator()
                quality = validator.validate_photo(image)

                redacted_img, pii_meta = redact(image)

                context["m0"] = {
                    **quality,
                    **pii_meta,
                    "status": "passed" if quality.get("passed") else "failed",
                    "redacted_image_b64": image_to_b64(redacted_img),
                    "inference_time_ms": round((time.time() - m0_start) * 1000),
                }

                # Use redacted image for subsequent modules
                processed_image = redacted_img

                result["quality_gate"] = context["m0"]
                result["modules_executed"].append("M0")
                logger.info(f"[Pipeline] M0 complete: passed={quality.get('passed')}")

            except Exception as e:
                logger.error(f"[Pipeline] M0 failed: {e}")
                result["modules_failed"].append("M0")
                result["errors"].append(f"M0: {str(e)}")
                processed_image = image
        else:
            result["modules_skipped"].append("M0")
            processed_image = image

        # ============================================================
        # M1 — Fraud Detection
        # ============================================================
        if "M1" in modules:
            try:
                logger.info("[Pipeline] Running M1: Fraud Detection")
                m1_start = time.time()

                from app.services.fraud_detector import FraudDetector

                detector = FraudDetector()
                # M1 must inspect the original evidence, not the redacted/re-encoded
                # image produced by M0, otherwise metadata is destroyed and the
                # redaction itself can create false tamper artifacts.
                fraud_result = detector.analyze(original_image, original_bytes)

                context["m1"] = {
                    **fraud_result,
                    "inference_time_ms": round((time.time() - m1_start) * 1000),
                }
                result["fraud_analysis"] = context["m1"]
                result["modules_executed"].append("M1")
                logger.info(f"[Pipeline] M1 complete: fraud_score={fraud_result.get('fraud_score')}")

            except Exception as e:
                logger.error(f"[Pipeline] M1 failed: {e}")
                result["modules_failed"].append("M1")
                result["errors"].append(f"M1: {str(e)}")
        else:
            result["modules_skipped"].append("M1")

        # ============================================================
        # M2 — Vehicle Identification
        # ============================================================
        if "M2" in modules:
            try:
                logger.info("[Pipeline] Running M2: Vehicle Identification")
                m2_start = time.time()

                from app.services.vehicle_classifier import VehicleClassifier

                # Write to temp file — YOLO needs file path
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    cv2.imwrite(tmp.name, processed_image)
                    tmp_path = tmp.name

                try:
                    classifier = VehicleClassifier()
                    veh_result = classifier.classify(tmp_path)
                    if veh_result is None:
                        veh_result = {
                            "vehicle_type": "UNKNOWN",
                            "confidence": None,
                            "raw_class": "unknown",
                            "display_name": "Unknown Vehicle",
                            "status": "model_not_available",
                            "needs_review": True,
                        }
                    else:
                        veh_result["status"] = "success"
                finally:
                    Path(tmp_path).unlink(missing_ok=True)

                veh_result["inference_time_ms"] = round((time.time() - m2_start) * 1000)
                context["m2"] = veh_result
                result["vehicle_id"] = veh_result
                result["modules_executed"].append("M2")
                logger.info(f"[Pipeline] M2 complete: {veh_result.get('vehicle_type')}")

            except Exception as e:
                logger.error(f"[Pipeline] M2 failed: {e}")
                result["modules_failed"].append("M2")
                result["errors"].append(f"M2: {str(e)}")
                context["m2"] = {
                    "vehicle_type": "UNKNOWN",
                    "confidence": None,
                    "status": "error",
                    "needs_review": True,
                }
                result["vehicle_id"] = context["m2"]
        else:
            result["modules_skipped"].append("M2")
            context["m2"] = {
                "vehicle_type": "UNKNOWN",
                "confidence": None,
                "status": "skipped",
                "needs_review": True,
            }

        # ============================================================
        # M3 — Part Segmentation
        # ============================================================
        m3_allowed, m3_gate_reason = self._vehicle_allows_car_damage_analysis(context.get("m2"))
        if "M3" in modules and m3_allowed:
            try:
                logger.info("[Pipeline] Running M3: Part Segmentation")
                m3_start = time.time()

                from app.services.part_segmenter import PartSegmenter

                segmenter = PartSegmenter(model_select=config.get("m3_model"))
                m3_result = segmenter.segment(processed_image)

                context["m3"] = m3_result
                result["parts"] = m3_result.get("parts", [])
                result["modules_executed"].append("M3")
                logger.info(f"[Pipeline] M3 complete: {m3_result.get('total_parts_detected')} parts")

            except Exception as e:
                logger.error(f"[Pipeline] M3 failed: {e}")
                result["modules_failed"].append("M3")
                result["errors"].append(f"M3: {str(e)}")
                context["m3"] = {"parts": []}
                result["parts"] = []
        elif "M3" in modules:
            result["modules_skipped"].append("M3")
            context["m3"] = {"parts": [], "status": "skipped", "reason": m3_gate_reason}
            result["parts"] = []
        else:
            result["modules_skipped"].append("M3")
            context["m3"] = {"parts": []}

        # ============================================================
        # M4 — Damage Detection + Classification + Severity (ENHANCED)
        # ============================================================
        m4_allowed, m4_gate_reason = self._vehicle_allows_car_damage_analysis(context.get("m2"))
        if "M4" in modules and m4_allowed:
            try:
                logger.info("[Pipeline] Running M4: Enhanced Damage Analysis")
                m4_start = time.time()

                from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced

                analyzer = DamageAnalyzerEnhanced()
                m4_result = analyzer.analyze(
                    processed_image,
                    parts=context.get("m3", {}).get("parts", [])
                )

                context["m4"] = m4_result
                result["damages"] = m4_result.get("damages", [])
                result["severity"] = m4_result.get("severity", {})
                result["modules_executed"].append("M4")

                # Intelligent structural internal part prediction (M3 + M4 combination)
                if "M3" in result["modules_executed"] and "M3" in modules:
                    logger.info("[Pipeline] Running M3 post-processing: Intelligent Internal Part Inference")
                    try:
                        from app.services.part_segmenter import PartSegmenter
                        seg_inferrer = PartSegmenter(model_select=config.get("m3_model"))
                        parts_list = cast(List[Dict[str, Any]], result.get("parts", []))
                        damages_list = cast(List[Dict[str, Any]], result.get("damages", []))
                        img_shape = (int(processed_image.shape[0]), int(processed_image.shape[1]))

                        inferred_parts = seg_inferrer.infer_internal_parts(
                            parts_list,
                            damages_list,
                            img_shape
                        )
                        # Re-assign damages to parts including inferred ones
                        updated_damages = analyzer._assign_parts_to_damages(damages_list, inferred_parts)
                        result["damages"] = updated_damages
                        m4_result["damages"] = updated_damages

                        # Update parts lists in both context and result
                        result["parts"] = inferred_parts
                        m3_ctx = cast(Dict[str, Any], context.get("m3", {}))
                        m3_ctx["parts"] = inferred_parts
                        m3_ctx["total_parts_detected"] = len(inferred_parts)
                        context["m3"] = m3_ctx

                        # Re-compute overall severity since critical parts affected may have changed!
                        updated_severity = analyzer._compute_overall_severity_enhanced(updated_damages, processed_image)
                        result["severity"] = updated_severity
                        m4_result["severity"] = updated_severity
                        logger.info(f"[Pipeline] Internal Part Inference complete: total parts={len(inferred_parts)}")
                    except Exception as inf_e:
                        logger.error(f"[Pipeline] Internal part inference post-processing failed: {inf_e}")

                sev_dict = cast(Dict[str, Any], result.get("severity", {}))
                logger.info(f"[Pipeline] M4 complete: {m4_result.get('total_damages')} damages, "
                            f"severity={sev_dict.get('severity_level')}, "
                            f"model={m4_result.get('model_used')}")

            except Exception as e:
                logger.error(f"[Pipeline] M4 failed: {e}")
                result["modules_failed"].append("M4")
                result["errors"].append(f"M4: {str(e)}")
                context["m4"] = {"damages": [], "severity": {}}
                result["damages"] = []
                result["severity"] = {}
        elif "M4" in modules:
            result["modules_skipped"].append("M4")
            context["m4"] = {"damages": [], "severity": {}, "status": "skipped", "reason": m4_gate_reason}
            result["damages"] = []
            result["severity"] = {}
        else:
            result["modules_skipped"].append("M4")
            context["m4"] = {"damages": [], "severity": {}}

        # ============================================================
        # M5 — Internal Damage Analysis
        # ============================================================
        if "M5" in modules:
            try:
                logger.info("[Pipeline] Running M5: Internal Damage Analysis")
                m5_start = time.time()

                from app.services.depth_estimator import DepthEstimator

                depth_estimator = DepthEstimator()
                damages_for_m5 = context.get("m4", {}).get("damages", [])
                vehicle_info_for_m5 = context.get("m2", {})
                parts_for_m5 = context.get("m3", {}).get("parts", [])
                severity_for_m5 = context.get("m4", {}).get("severity", {})

                m5_result = depth_estimator.estimate(
                    image=processed_image,
                    damages=damages_for_m5,
                    vehicle_info=vehicle_info_for_m5,
                    parts=parts_for_m5,
                    severity=severity_for_m5,
                )

                m5_result["inference_time_ms"] = round((time.time() - m5_start) * 1000)
                context["m5"] = m5_result
                result["depth_estimation"] = m5_result
                result["modules_executed"].append("M5")
                logger.info(
                    f"[Pipeline] M5 complete: method={m5_result.get('method')}, "
                    f"damages_analyzed={m5_result.get('num_damages_analyzed', 0)}, "
                    f"review_index={m5_result.get('vehicle_level_internal_damage_risk', 'unavailable')}"
                )

            except Exception as e:
                logger.error(f"[Pipeline] M5 failed: {e}")
                result["modules_failed"].append("M5")
                result["errors"].append(f"M5: {str(e)}")
                context["m5"] = {}
                result["depth_estimation"] = {}
        else:
            result["modules_skipped"].append("M5")
            context["m5"] = {}

        # ============================================================
        # M6 — Cost Estimation (ICVE) - ENHANCED V3
        # ============================================================
        if "M6" in modules:
            try:
                logger.info("[Pipeline] Running M6: Enhanced Cost Estimation")
                m6_start = time.time()

                vehicle_result = context.get("m2", {})
                vehicle_type = vehicle_result.get("vehicle_type", "UNKNOWN")
                damages = context.get("m4", {}).get("damages", [])

                if vehicle_type == "UNKNOWN" or vehicle_result.get("needs_review"):
                    cost_result = {
                        "status": "unavailable",
                        "estimate_status": "unavailable",
                        "claim_settlement_ready": False,
                        "total_cost": None,
                        "reason": "Vehicle classification requires review; no vehicle-specific estimate was produced.",
                    }
                elif "M4" not in result["modules_executed"]:
                    cost_result = {
                        "status": "unavailable",
                        "estimate_status": "unavailable",
                        "claim_settlement_ready": False,
                        "total_cost": None,
                        "reason": "M4 damage evidence is unavailable; no valuation was produced.",
                    }
                else:
                    from app.services.indicative_repair_estimator import (
                        estimate_indicative_repair_ranges,
                        m5_review_scope_items,
                    )

                    cost_result = estimate_indicative_repair_ranges(damages, vehicle_type)
                    m5_scope = m5_review_scope_items(context.get("m5", {}))
                    cost_result["cost_breakdown"].extend(m5_scope)
                    cost_result["m5_review_scope"] = m5_scope
                    cost_result["m5_review_count"] = len(m5_scope)
                    cost_result.update({
                        "status": cost_result["estimate_status"],
                        "claim_settlement_ready": False,
                        "total_cost": None,
                        "vehicle": {
                            "vehicle_type": vehicle_type,
                            "display_name": vehicle_result.get("display_name"),
                            "confidence": vehicle_result.get("confidence"),
                            "needs_review": False,
                        },
                        "reason": (
                            "Initial range uses broad published India-market repair guides. Confirm the detected part and repair action; a reviewer-supplied quote takes priority when entered."
                            if cost_result.get("estimated_range_inr") else
                            "No supported public guide range is available for these damage labels; enter a current workshop quote after confirming repair scope."
                        ),
                    })

                if "m5_review_scope" not in cost_result:
                    from app.services.indicative_repair_estimator import m5_review_scope_items

                    m5_scope = m5_review_scope_items(context.get("m5", {}))
                    cost_result["cost_breakdown"] = list(cost_result.get("cost_breakdown") or []) + m5_scope
                    cost_result["m5_review_scope"] = m5_scope
                    cost_result["m5_review_count"] = len(m5_scope)
                if cost_result.get("m5_review_count"):
                    cost_result.setdefault("notes", []).append(
                        "M5 possible internal components are unpriced physical-inspection fields and do not affect the initial range until confirmed and priced."
                    )

                cost_result["inference_time_ms"] = round((time.time() - m6_start) * 1000)
                context["m6"] = cost_result
                result["cost"] = cost_result
                result["modules_executed"].append("M6")
                logger.info(
                    "[Pipeline] M6 complete: status=%s settlement_ready=%s",
                    cost_result.get("status"), cost_result.get("claim_settlement_ready", False),
                )

            except Exception as e:
                logger.error(f"[Pipeline] M6 failed: {e}")
                result["modules_failed"].append("M6")
                result["errors"].append(f"M6: {str(e)}")
                context["m6"] = {
                    "status": "unavailable",
                    "estimate_status": "unavailable",
                    "claim_settlement_ready": False,
                    "total_cost": None,
                    "adjusted_total": None,
                    "cost_breakdown": [],
                    "reason": "Valuation failed; no price was produced.",
                }
                result["cost"] = context["m6"]
        else:
            result["modules_skipped"].append("M6")
            context["m6"] = {
                "status": "unavailable",
                "estimate_status": "unavailable",
                "claim_settlement_ready": False,
                "total_cost": None,
                "adjusted_total": None,
                "cost_breakdown": [],
                "reason": "M6 was skipped; no price was produced.",
            }

        # ============================================================
        # M7 — Report Generation (ENHANCED with LLM)
        # ============================================================
        if "M7" in modules:
            try:
                logger.info("[Pipeline] Running M7: Enhanced Report Generation")

                # Try enhanced version first (with LLM), fallback to template
                try:
                    from app.services.report_generator_enhanced import ReportGeneratorEnhanced
                    import os

                    # Get OpenRouter API key from environment or config
                    api_key = config.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY")

                    reporter = ReportGeneratorEnhanced(openrouter_api_key=api_key)
                    m7_result = reporter.generate(
                        image=processed_image,
                        quality_gate=context.get("m0", {}),
                        vehicle_id=context.get("m2", {}),
                        parts=context.get("m3", {}).get("parts", []),
                        damages=context.get("m4", {}).get("damages", []),
                        severity=context.get("m4", {}).get("severity", {}),
                        cost_estimate=context.get("m6", {}),
                        volume_data=context.get("m5", {}),
                        fraud_data=context.get("m1"),
                    )
                    logger.info("[Pipeline] M7 using enhanced version with LLM")

                except ImportError:
                    # Fallback to template-based version
                    logger.info("[Pipeline] M7 falling back to template version")
                    from app.services.report_generator_enhanced import ReportGeneratorEnhanced as ReportGenerator

                    reporter = ReportGenerator()
                    m7_result = reporter.generate(
                        image=processed_image,
                        quality_gate=context.get("m0", {}),
                        vehicle_id=context.get("m2", {}),
                        parts=context.get("m3", {}).get("parts", []),
                        damages=context.get("m4", {}).get("damages", []),
                        severity=context.get("m4", {}).get("severity", {}),
                        cost_estimate=context.get("m6", {}),
                        fraud_data=context.get("m1"),
                    )

                context["m7"] = m7_result
                result["report"] = m7_result
                result["modules_executed"].append("M7")
                logger.info(f"[Pipeline] M7 complete: report generated (version={m7_result.get('report_version')})")

            except Exception as e:
                logger.error(f"[Pipeline] M7 failed: {e}")
                result["modules_failed"].append("M7")
                result["errors"].append(f"M7: {str(e)}")
                result["report"] = {}
        else:
            result["modules_skipped"].append("M7")

        # ============================================================
        # Finalize
        # ============================================================
        result["total_time_ms"] = round((time.time() - start_time) * 1000)
        result["status"] = "success" if not result["modules_failed"] else "partial"

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        del original_image, original_bytes, context

        logger.info(f"[Pipeline] Complete in {result['total_time_ms']}ms — "
                     f"executed: {result['modules_executed']}, "
                     f"failed: {result['modules_failed']}")

        return result

    @staticmethod
    def _map_damage_to_cost_key(damage_type: str, part: str) -> str:
        """
        Map damage_type + part to a cost database key.
        Format: 'part-damage_type' (e.g., 'front-bumper-dent')
        """
        # Map part names to cost DB format
        part_mappings = {
            "front_bumper": "front-bumper",
            "rear_bumper": "rear-bumper",
            "hood": "bonnet",
            "trunk": "boot",
            "front_left_door": "doorouter",
            "front_right_door": "doorouter",
            "rear_left_door": "doorouter",
            "rear_right_door": "doorouter",
            "front_left_fender": "fender",
            "front_right_fender": "fender",
            "rear_left_fender": "quarter-panel",
            "rear_right_fender": "quarter-panel",
            "windshield": "windscreen",
            "rear_window": "rear-windscreen",
            "front_left_headlight": "Headlight",
            "front_right_headlight": "Headlight",
            "rear_left_taillight": "tail-light",
            "rear_right_taillight": "tail-light",
            "roof": "roof",
            "grille": "grille",
            "vehicle_body": "front-bumper",  # fallback
        }

        part_key = part_mappings.get(part, "front-bumper")

        # Map damage type
        damage_mappings = {
            "dent": "dent",
            "scratch": "scratch",
            "crack": "crack",
            "shatter": "crack",
            "deformation": "dent",
            "paint_damage": "scratch",
            # Broad surface damage keeps its M4 label; this is a cost proxy.
            "surface_damage": "scratch",
            "glass_damage": "crack",
        }

        damage_key = damage_mappings.get(damage_type, "dent")

        return f"{part_key}-{damage_key}"
