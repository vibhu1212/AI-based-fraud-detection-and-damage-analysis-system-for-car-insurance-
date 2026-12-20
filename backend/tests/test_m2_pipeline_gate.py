import pytest
import sys
import types
import numpy as np

from app.pipeline.orchestrator import PipelineOrchestrator


@pytest.mark.parametrize(
    "vehicle_result",
    [
        None,
        {},
        {"vehicle_type": "UNKNOWN"},
        {"vehicle_type": "BUS", "needs_review": False},
        {"vehicle_type": "CAR", "needs_review": True},
    ],
)
def test_m2_blocks_car_specific_modules_for_unsupported_or_uncertain_vehicle(vehicle_result):
    allowed, reason = PipelineOrchestrator._vehicle_allows_car_damage_analysis(vehicle_result)

    assert not allowed
    assert reason


def test_m2_allows_car_specific_modules_for_confident_car():
    allowed, reason = PipelineOrchestrator._vehicle_allows_car_damage_analysis(
        {"vehicle_type": "CAR", "needs_review": False}
    )

    assert allowed
    assert reason == ""


def test_orchestrator_skips_m3_m4_for_non_car_prediction(monkeypatch):
    class BusClassifier:
        def __init__(self):
            pass

        def classify(self, _path):
            return {"vehicle_type": "BUS", "confidence": 0.94, "needs_review": False}

    class MustNotRun:
        def __init__(self, *args, **kwargs):
            raise AssertionError("car-specific model should not be constructed")

    monkeypatch.setitem(
        sys.modules,
        "app.services.vehicle_classifier",
        types.SimpleNamespace(VehicleClassifier=BusClassifier),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.services.part_segmenter",
        types.SimpleNamespace(PartSegmenter=MustNotRun),
    )
    monkeypatch.setitem(
        sys.modules,
        "app.services.damage_analyzer_enhanced",
        types.SimpleNamespace(DamageAnalyzerEnhanced=MustNotRun),
    )

    result = PipelineOrchestrator().run(
        np.full((32, 48, 3), 100, dtype=np.uint8),
        modules=["M2", "M3", "M4"],
    )

    assert result["vehicle_id"]["vehicle_type"] == "BUS"
    assert result["modules_executed"] == ["M2"]
    assert {"M3", "M4"}.issubset(set(result["modules_skipped"]))
    assert result["parts"] == []
    assert result["damages"] == []
