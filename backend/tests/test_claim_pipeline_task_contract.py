"""Unit checks for review-only task serialization and Celery registration."""


def test_claim_pipeline_task_is_registered_with_submit_task_name():
    from app.tasks.pipeline import process_claim_pipeline

    assert process_claim_pipeline.name == "app.tasks.pipeline.process_claim_pipeline"


def test_task_serialization_drops_image_payloads_and_converts_numpy_values():
    import numpy as np
    from app.tasks.pipeline import _json_safe_without_images

    clean = _json_safe_without_images({
        "report": {"annotated_image_b64": "large-private-image"},
        "quality": np.float32(0.5),
        "boxes": np.array([[1, 2, 3, 4]], dtype=np.int32),
    })

    assert "annotated_image_b64" not in clean["report"]
    assert clean["quality"] == 0.5
    assert clean["boxes"] == [[1, 2, 3, 4]]


def test_task_persists_review_state_without_satisfying_p0_locks(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.models import Base, Claim, ClaimStatus
    from app.tasks import pipeline as task_module

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    test_session = sessionmaker(bind=engine)
    session = test_session()
    session.add(Claim(
        id="claim-test",
        policy_id="policy-test",
        customer_id="customer-test",
        status=ClaimStatus.SUBMITTED,
        p0_locks={
            "quality_gate_passed": False,
            "vin_hash_generated": False,
            "damage_detected": False,
            "damage_hash_generated": False,
            "duplicate_check_completed": False,
            "icve_estimate_generated": False,
        },
        extra_data={},
    ))
    session.commit()
    session.close()

    class EmptyStorage:
        def __init__(self):
            pass

    monkeypatch.setattr(task_module, "SessionLocal", test_session)
    monkeypatch.setattr(task_module, "StorageService", EmptyStorage)

    result = task_module.process_claim_pipeline("claim-test")

    verify = test_session()
    claim = verify.query(Claim).filter_by(id="claim-test").one()
    assert result["analysis_status"] == "processing_failed_review_required"
    assert claim.status == ClaimStatus.SURVEYOR_REVIEW
    assert all(value is False for value in claim.p0_locks.values())
    assert claim.extra_data["ai_analysis"]["claim_decision"] is None
    verify.close()
    engine.dispose()


def test_task_runs_and_persists_per_image_review_draft(monkeypatch, tmp_path):
    import cv2
    import numpy as np
    import sys
    import types
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.models import Base, CaptureAngle, Claim, ClaimStatus, MediaAsset, MediaType
    from app.tasks import pipeline as task_module

    ok, encoded = cv2.imencode(".jpg", np.full((24, 32, 3), 100, dtype=np.uint8))
    assert ok
    image_path = tmp_path / "claim.jpg"
    image_path.write_bytes(encoded.tobytes())

    class FakeStorage:
        def __init__(self):
            pass

        def download_file(self, _key):
            return image_path

    class FakeOrchestrator:
        FAST_TRACK_MODULES = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]

        def run(self, image, image_bytes, modules):
            assert image.shape == (24, 32, 3)
            assert image_bytes == encoded.tobytes()
            assert modules == self.FAST_TRACK_MODULES
            return {
                "status": "success",
                "pipeline_version": "test",
                "modules_executed": modules,
                "modules_skipped": [],
                "modules_failed": [],
                "errors": [],
                "damages": [{"damage_type": "dent", "confidence": 0.7}],
                "report": {"report_status": "draft_requires_human_review", "annotated_image_b64": "large"},
            }

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    test_session = sessionmaker(bind=engine)
    session = test_session()
    session.add(Claim(
        id="claim-with-image",
        policy_id="policy-test",
        customer_id="customer-test",
        status=ClaimStatus.SUBMITTED,
        p0_locks={"quality_gate_passed": False, "vin_hash_generated": False, "damage_detected": False,
                  "damage_hash_generated": False, "duplicate_check_completed": False, "icve_estimate_generated": False},
        extra_data={},
    ))
    session.add(MediaAsset(
        id="media-test",
        claim_id="claim-with-image",
        media_type=MediaType.IMAGE,
        capture_angle=CaptureAngle.DETAIL,
        object_key="original/claim-with-image/claim.jpg",
        content_type="image/jpeg",
        size_bytes=len(encoded),
        width=32,
        height=24,
        sha256_hash="a" * 64,
    ))
    session.commit()
    session.close()

    monkeypatch.setattr(task_module, "SessionLocal", test_session)
    monkeypatch.setattr(task_module, "StorageService", FakeStorage)
    monkeypatch.setitem(
        sys.modules,
        "app.pipeline.orchestrator",
        types.SimpleNamespace(PipelineOrchestrator=FakeOrchestrator),
    )

    result = task_module.process_claim_pipeline("claim-with-image")

    verify = test_session()
    claim = verify.query(Claim).filter_by(id="claim-with-image").one()
    image_result = claim.extra_data["ai_analysis"]["images"][0]
    assert result["analysis_status"] == "draft_ready_for_surveyor"
    assert claim.status == ClaimStatus.SURVEYOR_REVIEW
    assert image_result["evidence"]["report"]["report_status"] == "draft_requires_human_review"
    assert "annotated_image_b64" not in image_result["evidence"]["report"]
    assert all(value is False for value in claim.p0_locks.values())
    verify.close()
    engine.dispose()
