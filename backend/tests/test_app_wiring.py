"""Application wiring tests.

These guard the Phase 1 cleanup: after the classification experiment was
removed, the app must still import and must NOT still register its router.
"""

from __future__ import annotations

import importlib

import pytest


def test_app_module_imports():
    """``app.main`` must import without raising."""
    module = importlib.import_module("app.main")
    assert module is not None


def test_health_endpoint_returns_200(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200, resp.text


def test_pipeline_endpoint_is_registered(app):
    paths = [getattr(r, "path", "") for r in app.routes]
    assert any(p.endswith("/pipeline/run") for p in paths), "pipeline run route missing"
    assert any(p.endswith("/pipeline/health") for p in paths), "pipeline health route missing"


def test_module_testing_routes_are_registered(app):
    paths = [getattr(r, "path", "") for r in app.routes]
    assert any("/modules/{module_id}/process" in p for p in paths), "module process route missing"


def test_removed_classification_router_is_gone(app):
    """Phase 1: the classification-experiment router must not be mounted."""
    with pytest.raises(ImportError):
        importlib.import_module("app.api.classification_experiment")

    tags = {t for r in app.routes for t in getattr(r, "tags", [])}
    assert "Classification Experiment" not in tags


@pytest.mark.parametrize(
    "service_module,attr",
    [
        ("app.services.part_segmenter", "PartSegmenter"),
        ("app.services.damage_analyzer_enhanced", "DamageAnalyzerEnhanced"),
        ("app.services.vehicle_classifier", "VehicleClassifier"),
        ("app.services.fraud_detector", "FraudDetector"),
        ("app.services.cost_estimator_v3", "CostEstimatorV3"),
        ("app.services.report_generator_enhanced", "ReportGeneratorEnhanced"),
        ("app.services.quality_gate_enhanced", "EnhancedQualityGateValidator"),
    ],
)
def test_live_pipeline_services_importable(service_module, attr):
    """Every service the orchestrator reaches for must still resolve."""
    mod = importlib.import_module(service_module)
    assert hasattr(mod, attr), f"{service_module} is missing {attr}"


def test_orchestrator_module_list_unchanged():
    from app.pipeline.orchestrator import PipelineOrchestrator

    expected = ["M0", "M1", "M2", "M3", "M4", "M6", "M7"]
    assert PipelineOrchestrator.DEFAULT_MODULES == expected
    assert PipelineOrchestrator.FAST_TRACK_MODULES == expected


def test_orchestrator_expands_module_prerequisites_in_pipeline_order():
    from app.pipeline.orchestrator import PipelineOrchestrator

    assert PipelineOrchestrator.expand_module_dependencies(["M6"]) == ["M2", "M3", "M4", "M6"]
    assert PipelineOrchestrator.expand_module_dependencies(["m7"]) == ["M0", "M1", "M2", "M3", "M4", "M6", "M7"]
    assert PipelineOrchestrator.expand_module_dependencies(["M1"]) == ["M1"]


def test_m5_is_explicitly_opt_in_for_pipeline_dependencies():
    from app.pipeline.orchestrator import PipelineOrchestrator

    assert "M5" not in PipelineOrchestrator.expand_module_dependencies(["M7"])
    assert "M5" in PipelineOrchestrator.expand_module_dependencies(["M5"])


def test_m0_does_not_treat_scene_coverage_proxy_as_vehicle_detection():
    import numpy as np
    from app.services.quality_gate_enhanced import EnhancedQualityGateValidator

    image = np.zeros((600, 900, 3), dtype=np.uint8)
    image[:, :] = (45, 70, 100)
    cv2 = pytest.importorskip("cv2")
    cv2.rectangle(image, (180, 180), (720, 450), (220, 220, 220), 8)
    result = EnhancedQualityGateValidator().validate_photo(image)

    assert result["passed"] is True
    assert result["vehicle_coverage_pct"] is None
    assert result["detailed_analysis"]["coverage"]["status"] == "not_measured"
    assert result["rejection_code"] == ""


def test_m0_quality_warnings_do_not_block_a_decodable_closeup():
    import numpy as np
    from app.services.quality_gate_enhanced import EnhancedQualityGateValidator

    image = np.full((700, 1000, 3), (70, 90, 120), dtype=np.uint8)
    result = EnhancedQualityGateValidator().validate_photo(image)

    assert result["passed"] is True
    assert result["quality_decision"] == "recapture_recommended"
    assert result["quality_score_type"] == "uncalibrated_review_index_not_probability"
    assert result["quality_score"] is None
    assert isinstance(result["quality_review_index"], float)
    assert result["recommendation_code"] == "RECAPTURE_RECOMMENDED"


def test_m0_exposes_unavailable_reference_iqa_metrics_as_unavailable():
    import numpy as np
    from app.services.quality_gate_enhanced import EnhancedQualityGateValidator

    rng = np.random.default_rng(7)
    image = rng.integers(30, 220, size=(600, 900, 3), dtype=np.uint8)
    result = EnhancedQualityGateValidator().validate_photo(image)

    assert result["brisque"] is None
    assert result["niqe"] is None
    assert result["jpeg_quality"] is None
    assert result["quality_score_type"] == "uncalibrated_review_index_not_probability"
    assert result["quality_score"] is None


def test_m0_rejects_invalid_array_shape_explicitly():
    import numpy as np
    from app.services.quality_gate_enhanced import EnhancedQualityGateValidator

    with pytest.raises(ValueError, match="Image is empty or invalid"):
        EnhancedQualityGateValidator().validate_photo(np.array([]))
