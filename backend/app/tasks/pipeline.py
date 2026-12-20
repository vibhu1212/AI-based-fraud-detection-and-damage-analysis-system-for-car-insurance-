"""Persist an AI draft for submitted claims; never approve or settle claims."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from celery import shared_task
from sqlalchemy.orm.attributes import flag_modified

from app.models.base import SessionLocal
from app.models.claim import Claim, ClaimStateTransition
from app.models.enums import ClaimStatus, MediaType
from app.models.media import MediaAsset
from app.services.storage import StorageService

logger = logging.getLogger(__name__)


def _json_safe_without_images(value: Any) -> Any:
    """Convert model values to JSON types and omit large encoded image payloads."""
    if isinstance(value, dict):
        return {
            str(key): _json_safe_without_images(item)
            for key, item in value.items()
            if not str(key).lower().endswith(("_b64", "_base64"))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_without_images(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _load_media_image(storage: StorageService, media: MediaAsset) -> tuple[bytes, np.ndarray]:
    path = storage.download_file(media.object_key)
    if path is None:
        raise FileNotFoundError(f"Stored image is missing for media {media.id}")
    encoded = Path(path).read_bytes()
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Stored media {media.id} is not a decodable image")
    return encoded, image


@shared_task(name="app.tasks.pipeline.process_claim_pipeline")
def process_claim_pipeline(claim_id: str) -> dict[str, Any]:
    """Run the review pipeline on claim images and persist an auditable draft.

    This task intentionally does not satisfy P0 locks, produce a settlement
    amount, or make a claim decision. A surveyor must verify each result.
    """
    db = SessionLocal()
    try:
        claim = db.query(Claim).filter(Claim.id == claim_id).first()
        if claim is None:
            return {"success": False, "claim_id": claim_id, "error": "Claim not found"}
        if claim.status not in {ClaimStatus.SUBMITTED, ClaimStatus.ANALYZING}:
            return {
                "success": False,
                "claim_id": claim_id,
                "error": f"Claim status {claim.status.value} is not eligible for analysis",
            }

        old_status = claim.status
        claim.status = ClaimStatus.ANALYZING
        db.commit()

        media_items = (
            db.query(MediaAsset)
            .filter(MediaAsset.claim_id == claim_id, MediaAsset.media_type == MediaType.IMAGE)
            .order_by(MediaAsset.uploaded_at.asc())
            .all()
        )
        storage = StorageService()
        from app.pipeline.orchestrator import PipelineOrchestrator

        orchestrator = PipelineOrchestrator()
        image_results = []
        for media in media_items:
            try:
                image_bytes, image = _load_media_image(storage, media)
                output = orchestrator.run(
                    image,
                    image_bytes=image_bytes,
                    modules=PipelineOrchestrator.FAST_TRACK_MODULES,
                )
                image_results.append({
                    "media_id": media.id,
                    "capture_angle": media.capture_angle.value if media.capture_angle else None,
                    "status": output.get("status", "unknown"),
                    "pipeline_version": output.get("pipeline_version"),
                    "modules_executed": output.get("modules_executed", []),
                    "modules_skipped": output.get("modules_skipped", []),
                    "modules_failed": output.get("modules_failed", []),
                    "errors": output.get("errors", []),
                    "evidence": _json_safe_without_images({
                        "quality_gate": output.get("quality_gate"),
                        "fraud_analysis": output.get("fraud_analysis"),
                        "vehicle_id": output.get("vehicle_id"),
                        "parts": output.get("parts", []),
                        "damages": output.get("damages", []),
                        "severity": output.get("severity", {}),
                        "cost": output.get("cost", {}),
                        "report": output.get("report", {}),
                    }),
                    "human_review_required": True,
                })
            except Exception as exc:
                logger.exception("Image analysis failed for claim %s, media %s", claim_id, media.id)
                image_results.append({
                    "media_id": media.id,
                    "capture_angle": media.capture_angle.value if media.capture_angle else None,
                    "status": "error",
                    "error": str(exc),
                    "human_review_required": True,
                })

        successful = sum(1 for item in image_results if item["status"] in {"success", "partial"})
        analysis_status = "draft_ready_for_surveyor" if successful else "processing_failed_review_required"
        extra_data = dict(claim.extra_data or {})
        extra_data["ai_analysis"] = {
            "status": analysis_status,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pipeline_mode": "fast_track_without_unvalidated_M5_geometry",
            "image_count": len(image_results),
            "successful_image_count": successful,
            "images": image_results,
            "human_approval_required": True,
            "claim_decision": None,
            "claim_settlement_ready": False,
        }
        claim.extra_data = extra_data
        flag_modified(claim, "extra_data")
        claim.status = ClaimStatus.SURVEYOR_REVIEW
        claim.analyzed_at = datetime.now(timezone.utc)
        # Preserve every P0 lock as-is. These modules are not independently
        # validated enough to satisfy the claim's production review gates.
        db.add(ClaimStateTransition(
            claim_id=claim.id,
            from_status=old_status,
            to_status=ClaimStatus.SURVEYOR_REVIEW,
            actor_user_id=None,
            reason="Automated analysis draft recorded; all P0 locks remain subject to human verification",
        ))
        db.commit()
        return {
            "success": successful > 0,
            "claim_id": claim_id,
            "analysis_status": analysis_status,
            "images_processed": len(image_results),
            "images_with_results": successful,
            "human_review_required": True,
        }
    except Exception as exc:
        logger.exception("Claim pipeline task failed for claim %s", claim_id)
        db.rollback()
        claim = db.query(Claim).filter(Claim.id == claim_id).first()
        if claim is not None:
            extra_data = dict(claim.extra_data or {})
            extra_data["ai_analysis"] = {
                "status": "processing_failed_review_required",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "error": str(exc),
                "human_approval_required": True,
                "claim_decision": None,
                "claim_settlement_ready": False,
            }
            claim.extra_data = extra_data
            flag_modified(claim, "extra_data")
            if claim.status == ClaimStatus.ANALYZING:
                claim.status = ClaimStatus.SURVEYOR_REVIEW
            db.commit()
        return {"success": False, "claim_id": claim_id, "error": str(exc)}
    finally:
        db.close()
