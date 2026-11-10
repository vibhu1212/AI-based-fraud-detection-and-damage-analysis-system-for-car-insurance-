"""
Pipeline API — Endpoints for running the full damage analysis pipeline.

POST /api/pipeline/run      — Run full pipeline on uploaded images
GET  /api/pipeline/health    — Check all module readiness
"""
import asyncio
import functools
import logging
import numpy as np
import cv2
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from typing import List, Optional

logger = logging.getLogger(__name__)
router = APIRouter()

# Server-side timeout for the full pipeline (seconds)
PIPELINE_TIMEOUT_SEC = 300


def _sanitize(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _read_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    return img


@router.post("/pipeline/run")
async def run_pipeline(
    files: List[UploadFile] = File(...),
    modules: Optional[str] = Query(
        None,
        description="Comma-separated list of module IDs to run (e.g., 'M0,M2,M3,M4,M6,M7'). Default: all."
    ),
    m3_model: Optional[str] = Query(
        None,
        description="M3 part segmentation model to use ('surveyor', 'google', 'combined'). Default: combined/default."
    ),
):
    """
    Run the full damage analysis pipeline on uploaded image(s).

    Returns a unified result containing:
    - Quality gate assessment
    - Vehicle identification
    - Part segmentation
    - Damage detection + classification + severity
    - Cost estimation
    - Survey report

    Module M5 (3D Depth) is deferred by default unless specified.
    """
    from app.pipeline.orchestrator import PipelineOrchestrator

    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required")

    # Parse module list
    module_list = None
    if modules:
        module_list = [m.strip().upper() for m in modules.split(",")]

    results = []
    loop = asyncio.get_event_loop()

    for file in files:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail=f"File {file.filename} is not an image")

        data = await file.read()  # type: ignore
        logger.info(f"[Pipeline] Processing: {file.filename} ({len(data)} bytes)")

        try:
            img = _read_image(data)
            orchestrator = PipelineOrchestrator()

            # Run the heavy synchronous pipeline in a thread-pool executor so we
            # don't block the asyncio event loop (which would freeze the server,
            # suppress all log output, and cause the frontend to hang).
            run_fn = functools.partial(
                orchestrator.run,
                img,
                image_bytes=data,
                modules=module_list,
                config={"m3_model": m3_model},
            )
            try:
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, run_fn),
                    timeout=PIPELINE_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                logger.error(f"[Pipeline] Timed out after {PIPELINE_TIMEOUT_SEC}s for {file.filename}")
                results.append({
                    "filename": file.filename,
                    "status": "error",
                    "message": f"Pipeline timed out after {PIPELINE_TIMEOUT_SEC} seconds",
                })
                continue

            result["filename"] = file.filename
            results.append(_sanitize(result))
        except Exception as e:
            logger.exception(f"[Pipeline] Failed for {file.filename}: {e}")
            results.append({
                "filename": file.filename,
                "status": "error",
                "message": str(e),
            })

    return results if len(results) > 1 else results[0]


@router.get("/pipeline/health")
async def pipeline_health():
    """
    Check readiness of all pipeline modules.
    Returns per-module health status and available models.
    Each module check runs in a thread pool so it never blocks the event loop.
    """
    loop = asyncio.get_event_loop()

    def _check_modules():
        """Run all blocking model-load checks in a background thread."""
        module_status = {}

        # M0 — Quality Gate (always available, no model needed)
        module_status["M0"] = {"name": "Quality Gate + PII", "available": True, "model": "YOLO11m + Haar"}

        # M1 — Fraud Detection
        try:
            from app.services.fraud_detector import FraudDetector
            fd = FraudDetector()
            runtime = fd.get_runtime_status()
            module_status["M1"] = {
                "name": "Fraud Detection (Forensics)",
                "available": True,
                "model": runtime.get("model_name", "ELA Heuristic") if runtime.get("model_available") else "ELA Heuristic",
                "model_available": runtime.get("model_available", False),
                "model_loaded": runtime.get("model_loaded", False),
                "model_enabled": runtime.get("model_enabled", False),
                "runtime_mode": runtime.get("runtime_mode", "heuristic_only"),
                "promotion_status": runtime.get("promotion_status"),
                "generalization_risk": runtime.get("generalization_risk"),
                "source_run": runtime.get("source_run"),
            }
        except Exception:
            module_status["M1"] = {"name": "Fraud Detection", "available": False, "model": "error"}

        # M2 — Vehicle Identification
        try:
            from app.services.vehicle_classifier import VehicleClassifier
            vc = VehicleClassifier()
            module_status["M2"] = {
                "name": "Vehicle Identification",
                "available": vc.is_available(),
                "model": "YOLOv8n-cls" if vc.is_available() else "not loaded",
            }
        except Exception:
            module_status["M2"] = {"name": "Vehicle Identification", "available": False, "model": "error"}

        # M3 — Part Segmentation
        try:
            from app.services.part_segmenter import PartSegmenter
            ps = PartSegmenter()
            model_info = ps.get_model_info()
            module_status["M3"] = {
                "name": "Part Segmentation",
                "available": True,
                "model": model_info.get("model_name", "heuristic"),
                "model_type": model_info.get("model_type", "heuristic"),
            }
        except Exception:
            module_status["M3"] = {"name": "Part Segmentation", "available": False, "model": "error"}

        # M4 — Damage Analysis (Enhanced)
        try:
            from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced
            da = DamageAnalyzerEnhanced()
            module_status["M4"] = {
                "name": "Damage Analysis (Enhanced)",
                "available": da.is_available(),
                "model": getattr(da, "active_model", "unknown"),
                "min_confidence": getattr(da, "min_confidence", 0.0),
            }
        except Exception:
            module_status["M4"] = {"name": "Damage Analysis", "available": False, "model": "error"}

        # M5 — 3D Depth Estimation
        # Do NOT instantiate DepthEstimator here — it triggers a full model download.
        # Instead report its static metadata.
        try:
            from app.services.depth_estimator import DepthEstimator
            de_cls = DepthEstimator
            module_status["M5"] = {
                "name": "3D Depth Estimation",
                "available": True,
                "model": getattr(de_cls, "VERSION", "3.0.0"),
            }
        except Exception:
            module_status["M5"] = {"name": "3D Depth Estimation", "available": False, "model": "error"}

        # M6 — Cost Estimation (Enhanced V3)
        module_status["M6"] = {
            "name": "ICVE Pricing (Enhanced V3)",
            "available": True,
            "model": "production-grade v3.0",
            "features": ["realistic_costs", "labor_included", "size_weighting", "confidence_adjustment"]
        }

        # M7 — Report Generator (Enhanced with LLM)
        try:
            import os
            from app.services.report_generator_enhanced import ReportGeneratorEnhanced  # noqa: F401
            api_key = os.getenv("OPENROUTER_API_KEY")
            module_status["M7"] = {
                "name": "Report Generator (Enhanced)",
                "available": True,
                "model": "enhanced v2.0",
                "llm_enabled": bool(api_key),
                "llm_model": "claude-3.5-sonnet" if api_key else None,
            }
        except ImportError:
            module_status["M7"] = {
                "name": "Report Generator",
                "available": True,
                "model": "template-based v1.0",
                "llm_enabled": False,
            }

        return module_status

    try:
        module_status = await asyncio.wait_for(
            loop.run_in_executor(None, _check_modules),
            timeout=30,
        )
    except asyncio.TimeoutError:
        module_status = {
            f"M{i}": {"name": f"Module M{i}", "available": False, "model": "health-check-timeout"}
            for i in range(8)
        }

    available_count = sum(1 for m in module_status.values() if m.get("available"))
    total_count = len(module_status)

    return {
        "status": "healthy" if available_count >= 5 else "degraded",
        "modules_available": available_count,
        "modules_total": total_count,
        "modules": module_status,
    }
