"""Regression tests for preventing fallback vehicle IDs and unsupported pricing."""

from __future__ import annotations

import sys
import types

import numpy as np


class FakeDepthEstimator:
    def __init__(self):
        pass

    def estimate(self, **_kwargs):
        return {"status": "success", "possible_internal_components": [], "analyses": []}


def _stub_depth_estimator(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "app.services.depth_estimator",
        types.SimpleNamespace(DepthEstimator=FakeDepthEstimator),
    )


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
    _stub_depth_estimator(monkeypatch)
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


def test_orchestrator_m6_estimator_error_does_not_look_like_zero_cost(monkeypatch):
    _stub_depth_estimator(monkeypatch)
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

    def failing_estimator(*_args, **_kwargs):
        raise RuntimeError("guide estimator unavailable")

    monkeypatch.setitem(sys.modules, "app.services.vehicle_classifier", types.SimpleNamespace(VehicleClassifier=ValidClassifier))
    monkeypatch.setitem(sys.modules, "app.services.damage_analyzer_enhanced", types.SimpleNamespace(DamageAnalyzerEnhanced=FakeDamageAnalyzer))
    monkeypatch.setitem(sys.modules, "app.services.indicative_repair_estimator", types.SimpleNamespace(
        estimate_indicative_repair_ranges=failing_estimator,
        m5_review_scope_items=lambda _result: [],
    ))

    from app.pipeline.orchestrator import PipelineOrchestrator

    result = PipelineOrchestrator().run(
        np.full((32, 48, 3), 100, dtype=np.uint8),
        modules=["M2", "M4", "M6"],
    )

    assert result["cost"]["status"] == "unavailable"
    assert result["cost"]["total_cost"] is None
    assert result["cost"]["adjusted_total"] is None
    assert "failed" in result["cost"]["reason"].lower()


def test_image_only_m6_testing_endpoint_builds_unpriced_review_scope(monkeypatch):
    class FakeOrchestrator:
        def run(self, *_args, **_kwargs):
            return {
                "vehicle_id": {"vehicle_type": "CAR", "display_name": "Car", "confidence": 0.95},
                "damages": [{"damage_type": "dent", "part_name": "rear bumper", "confidence": 0.8}],
                "depth_estimation": {
                    "status": "success",
                    "analyses": [{
                        "damage_index": 0,
                        "damage_type": "dent",
                        "part_name": "rear bumper",
                        "risk_level": "HIGH",
                        "internal_damage_probability": 0.55,
                        "possible_internal_components": ["Crash Absorber", "Parking Sensors"],
                    }],
                },
                "modules_executed": ["M2", "M3", "M4", "M5"],
                "modules_failed": [],
            }

    monkeypatch.setattr("app.pipeline.orchestrator.PipelineOrchestrator", FakeOrchestrator)
    from app.api.modules import _run_m6
    import cv2

    ok, encoded = cv2.imencode(".jpg", np.full((16, 16, 3), 120, dtype=np.uint8))
    assert ok

    result = _run_m6(encoded.tobytes())

    assert result["status"] == "indicative_range"
    assert result["estimate_status"] == "indicative_range"
    assert result["claim_settlement_ready"] is False
    assert result["total_cost"] is None
    assert result["estimated_range_inr"]["low_inr"] > 0
    assert result["cost_breakdown"][0]["part"] == "rear bumper"
    assert result["cost_breakdown"][0]["estimated_low_inr"] > 0
    assert result["required_quote_inputs"]
    assert result["m5_review_count"] == 2
    assert result["cost_breakdown"][1]["source_module"] == "M5"
    assert result["cost_breakdown"][1]["estimated_low_inr"] is None
