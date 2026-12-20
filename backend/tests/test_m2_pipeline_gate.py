import pytest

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
