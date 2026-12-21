"""
Pipeline API — Endpoints for running the full damage analysis pipeline.

POST /api/pipeline/run      — Run full pipeline on uploaded images
GET  /api/pipeline/health    — Check all module readiness
"""
import asyncio
import functools
import io
import logging
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, UnidentifiedImageError
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from typing import List, Optional
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Server-side timeout for the full pipeline (seconds)
PIPELINE_TIMEOUT_SEC = 300
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_REQUEST_SIZE_BYTES = 40 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_FILES_PER_REQUEST = 10
PIPELINE_ADMISSION_TIMEOUT_SEC = 2
SUPPORTED_MODULES = {f"M{i}" for i in range(8)}
SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png"}
_PIPELINE_ADMISSION = asyncio.Semaphore(1)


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


def _validate_upload(data: bytes, content_type: Optional[str]) -> tuple[int, int]:
    """Validate encoded image size, format, and declared/actual dimensions."""
    if not data:
        raise ValueError("Image file is empty")
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise OverflowError(f"Image exceeds the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit")
    if content_type not in SUPPORTED_IMAGE_TYPES:
        raise ValueError("Only JPEG and PNG images are supported")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Only JPEG and PNG image data are supported")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions are invalid or exceed the 40 megapixel limit")
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Image data is invalid or corrupted") from exc
    return width, height


def _parse_module_list(modules: Optional[str]) -> Optional[List[str]]:
    if not modules:
        return None
    parsed = [module_id.strip().upper() for module_id in modules.split(",")]
    if not parsed or any(not module_id for module_id in parsed):
        raise ValueError("Module list contains an empty module ID")
    if len(set(parsed)) != len(parsed):
        raise ValueError("Module list contains duplicate module IDs")
    unsupported = sorted(set(parsed) - SUPPORTED_MODULES)
    if unsupported:
        raise ValueError(f"Unsupported module IDs: {', '.join(unsupported)}")
    return parsed


def _run_pipeline(orchestrator, image, image_bytes, module_list, m3_model):
    """Synchronous worker body; called only after admission control."""
    return orchestrator.run(
        image,
        image_bytes=image_bytes,
        modules=module_list,
        config={"m3_model": m3_model},
    )


@router.post("/pipeline/run")
async def run_pipeline(
    files: List[UploadFile] = File(...),
    modules: Optional[str] = Query(
        None,
        description="Comma-separated module IDs. Default runs M0-M4 and M6-M7; M5 is opt-in because its external depth model is large and can be slow on CPU."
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

    M5 (3D Depth) is deferred by default. Include M5 in ``modules`` to run
    it explicitly; its external model may require a large first download.
    """
    from app.pipeline.orchestrator import PipelineOrchestrator

    # These experimental inference endpoints have no claim ownership, audit,
    # or authorization contract. Do not expose them as production APIs.
    if not settings.DEBUG:
        raise HTTPException(status_code=404, detail="Pipeline test endpoint is disabled outside development mode")

    if not files:
        raise HTTPException(status_code=400, detail="At least one image file is required")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(status_code=413, detail=f"A request may contain at most {MAX_FILES_PER_REQUEST} images")

    # Parse module list
    try:
        module_list = _parse_module_list(modules)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if m3_model is not None and m3_model not in {"surveyor", "google", "combined"}:
        raise HTTPException(status_code=400, detail="m3_model must be one of: surveyor, google, combined")

    results = []
    loop = asyncio.get_running_loop()
    total_upload_bytes = 0

    for image_index, file in enumerate(files, start=1):
        response_name = f"image_{image_index}"
        if file.content_type not in SUPPORTED_IMAGE_TYPES:
            raise HTTPException(status_code=400, detail=f"Image {image_index} must be JPEG or PNG")

        data = await file.read(MAX_FILE_SIZE_BYTES + 1)
        total_upload_bytes += len(data)
        if total_upload_bytes > MAX_REQUEST_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="Combined image payload exceeds the 40 MB request limit")
        logger.info("[Pipeline] Processing image %d (%d bytes)", image_index, len(data))

        try:
            _validate_upload(data, file.content_type)
            img = _read_image(data)
            orchestrator = PipelineOrchestrator()

            # Run the heavy synchronous pipeline in a thread-pool executor so we
            # don't block the asyncio event loop (which would freeze the server,
            # suppress all log output, and cause the frontend to hang).
            run_fn = functools.partial(_run_pipeline, orchestrator, img, data, module_list, m3_model)
            try:
                await asyncio.wait_for(
                    _PIPELINE_ADMISSION.acquire(),
                    timeout=PIPELINE_ADMISSION_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                results.append({
                    "filename": response_name,
                    "status": "busy",
                    "message": "Another full pipeline job is running; retry this image shortly.",
                })
                continue

            release_admission = True
            worker = None
            try:
                worker = loop.run_in_executor(None, run_fn)
                result = await asyncio.wait_for(
                    asyncio.shield(worker),
                    timeout=PIPELINE_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                logger.error("[Pipeline] Timed out after %ds for image %d", PIPELINE_TIMEOUT_SEC, image_index)
                # wait_for must not cancel the asyncio future while its worker
                # is still using the GPU. Keep the slot until the real worker
                # finishes so another request cannot overlap it.
                worker.add_done_callback(lambda _future: _PIPELINE_ADMISSION.release())
                release_admission = False
                results.append({
                    "filename": response_name,
                    "status": "error",
                    "message": f"Pipeline exceeded {PIPELINE_TIMEOUT_SEC} seconds; worker is still finishing and GPU capacity remains reserved.",
                })
                continue
            except asyncio.CancelledError:
                # A client disconnect cancels this coroutine, not its running
                # thread. Preserve GPU admission until the worker actually ends.
                if worker is not None and not worker.done():
                    worker.add_done_callback(lambda _future: _PIPELINE_ADMISSION.release())
                    release_admission = False
                raise
            finally:
                if release_admission:
                    _PIPELINE_ADMISSION.release()

            result["filename"] = response_name
            results.append(_sanitize(result))
        except OverflowError as e:
            raise HTTPException(status_code=413, detail=str(e)) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            logger.exception("[Pipeline] Failed for image %d: %s", image_index, type(e).__name__)
            results.append({
                "filename": response_name,
                "status": "error",
                "message": "Image processing failed; check server logs using the request context.",
            })

    return results if len(results) > 1 else results[0]


@router.get("/pipeline/health")
async def pipeline_health():
    """
    Check readiness of all pipeline modules.
    Returns per-module health status and available models.
    Each module check runs in a thread pool so it never blocks the event loop.
    """
    loop = asyncio.get_running_loop()

    def _check_modules():
        """Run all blocking model-load checks in a background thread."""
        module_status = {}

        # M0 quality metrics are model-free; PII depends on local weights and
        # has not yet passed a labeled privacy evaluation.
        repo_root = Path(__file__).resolve().parents[3]
        face_weights = repo_root / "backend/models/yolo11n_face.pt"
        plate_weights = repo_root / "backend/models/yolo11m_plates.pt"
        module_status["M0"] = {
            "name": "Image Quality + PII Review",
            "available": True,
            "model": "warning-only quality metrics",
            "pii_detection_assets_present": face_weights.exists() and plate_weights.exists(),
            "pii_privacy_verified": False,
        }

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
                "fallback_active": runtime.get("fallback_active", not runtime.get("model_loaded", False)),
                "expected_model_path": runtime.get("expected_model_path"),
                "assessment_semantics": "review indicators; not a calibrated fraud probability",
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
                "name": "Vehicle Category Classification",
                "available": vc.is_available(),
                "model": "local six-category classifier" if vc.is_available() else "not loaded",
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

        # M5 — 3D Depth Estimation. Do not instantiate the estimator here:
        # initialization may load a large model and perform network access.
        try:
            from app.services.depth_estimator import DepthEstimator
            de_cls = DepthEstimator
            module_status["M5"] = {
                "name": "3D Depth Estimation",
                "available": None,
                "status": "not_probed",
                "model": getattr(de_cls, "VERSION", "unknown"),
                "note": "Health check does not load or download depth weights.",
            }
        except Exception:
            module_status["M5"] = {"name": "3D Depth Estimation", "available": False, "model": "error"}

        # M6 — Cost Estimation (Enhanced V3)
        module_status["M6"] = {
            "name": "Repair Cost Estimation",
            "available": True,
            "model": "local reference-price estimator",
            "pricing_status": "illustrative; per-item source citations not verified",
            "claim_settlement_ready": False,
        }

        # M7 — Report Generator (Enhanced with LLM)
        try:
            from app.services.report_generator_enhanced import ReportGeneratorEnhanced  # noqa: F401
            reporter = ReportGeneratorEnhanced()
            module_status["M7"] = {
                "name": "Evidence-Grounded Draft Report",
                "available": True,
                "model": "deterministic template",
                "llm_enabled": reporter.llm_enabled,
                "claim_decision": "human surveyor review required",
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
