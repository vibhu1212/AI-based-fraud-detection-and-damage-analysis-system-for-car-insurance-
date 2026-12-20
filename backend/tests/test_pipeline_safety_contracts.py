"""Regression tests for preventing fallback vehicle IDs and unsupported pricing."""

from __future__ import annotations

import sys
import types

import numpy as np


def test_orchestrator_uses_unknown_vehicle_when_classifier_unavailable(monkeypatch):
    class UnavailableClassifier:
        def __init__(self):
            pass

        def classify(self, _path):
            return None

    monkeypatch.setitem(
        sys.modules,
        "app.services.vehicle_classifier",
        types.SimpleNamespace(VehicleClassifier=UnavailableClassifier),
    )

    from app.pipeline.orchestrator import PipelineOrchestrator

    result = PipelineOrchestrator().run(
        np.full((32, 48, 3), 100, dtype=np.uint8),
        modules=["M2"],
    )

    assert result["vehicle_id"]["vehicle_type"] == "UNKNOWN"
    assert result["vehicle_id"]["confidence"] is None
    assert result["vehicle_id"]["status"] == "model_not_available"
    assert result["vehicle_id"]["needs_review"] is True


def test_orchestrator_does_not_price_when_vehicle_classification_needs_review(monkeypatch):
    class NeedsReviewClassifier:
        def __init__(self):
            pass

        def classify(self, _path):
            return {
                "vehicle_type": "CAR",
                "confidence": 0.2,
                "needs_review": True,
                "status": "success",
            }

    class FakeDamageAnalyzer:
        def __init__(self):
            pass

        def analyze(self, _image, parts=None):
            return {
                "damages": [{"damage_type": "dent", "confidence": 0.9}],
                "severity": {"severity_level": "moderate"},
            }

    monkeypatch.setitem(
        sys.modules,
        "app.services.vehicle_classifier",
        types.SimpleNamespace(VehicleClassifier=NeedsReviewClassifier),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.services.damage_analyzer_enhanced",
        types.SimpleNamespace(DamageAnalyzerEnhanced=FakeDamageAnalyzer),
    )

    from app.pipeline.orchestrator import PipelineOrchestrator

    result = PipelineOrchestrator().run(
        np.full((32, 48, 3), 100, dtype=np.uint8),
        modules=["M2", "M4", "M6"],
    )

    assert result["cost"]["status"] == "unavailable"
    assert result["cost"]["total_cost"] is None
    assert result["cost"]["claim_settlement_ready"] is False
    assert "review" in result["cost"]["reason"].lower()


def test_orchestrator_m6_error_does_not_look_like_zero_cost(monkeypatch):
    class ValidClassifier:
        def __init__(self):
            pass

        def classify(self, _path):
            return {"vehicle_type": "CAR", "confidence": 0.95, "status": "success"}

    class FakeDamageAnalyzer:
        def __init__(self):
            pass

        def analyze(self, _image, parts=None):
            return {"damages": [{"damage_type": "dent", "confidence": 0.9}], "severity": {}}

    class FailingEstimator:
        def __init__(self):
            pass

        def estimate_with_severity(self, **_kwargs):
            raise RuntimeError("quote service unavailable")

    monkeypatch.setitem(sys.modules, "app.services.vehicle_classifier", types.SimpleNamespace(VehicleClassifier=ValidClassifier))
    monkeypatch.setitem(sys.modules, "app.services.damage_analyzer_enhanced", types.SimpleNamespace(DamageAnalyzerEnhanced=FakeDamageAnalyzer))
    monkeypatch.setitem(sys.modules, "app.services.cost_estimator_v3", types.SimpleNamespace(CostEstimatorV3=FailingEstimator))

    from app.pipeline.orchestrator import PipelineOrchestrator

    result = PipelineOrchestrator().run(
        np.full((32, 48, 3), 100, dtype=np.uint8),
        modules=["M2", "M4", "M6"],
    )

    assert result["cost"]["status"] == "unavailable"
    assert result["cost"]["total_cost"] is None
    assert result["cost"]["adjusted_total"] is None
    assert "failed" in result["cost"]["reason"].lower()


def test_image_only_m6_testing_endpoint_never_returns_fabricated_price():
    from app.api.modules import _run_m6
    import cv2

    ok, encoded = cv2.imencode(".jpg", np.full((16, 16, 3), 120, dtype=np.uint8))
    assert ok

    result = _run_m6(encoded.tobytes())

    assert result["status"] == "unavailable"
    assert result["estimate_status"] == "unavailable"
    assert result["claim_settlement_ready"] is False
    assert result["total_cost"] is None
    assert result["required_inputs"]
