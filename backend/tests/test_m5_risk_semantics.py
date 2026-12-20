from app.services.schema import build_m5_response
from app.services.m5_config import M5DepthSource


def test_m5_unvalidated_internal_score_is_labeled_as_review_index():
    source_prediction = {
        "probability": 0.82,
        "has_internal_damage": True,
        "binary_label": "INTERNAL_DAMAGE",
        "risk_level": "HIGH",
    }
    internal = {
        "analyses": [{"internal_damage_prediction": source_prediction}],
        "vehicle_level_internal_damage_risk": 0.73,
        "binary_classification": {
            "has_internal_damage": True,
            "label": "INTERNAL_DAMAGE",
            "threshold": 0.5,
            "confidence": 0.73,
        },
    }

    result = build_m5_response(
        [],
        depth_source=M5DepthSource.UNAVAILABLE,
        depth_method="none",
        active_methods=[],
        internal_damage=internal,
    )

    prediction = result["analyses"][0]["internal_damage_prediction"]
    assert prediction["risk_index"] == 0.82
    assert "probability" not in prediction
    assert "has_internal_damage" not in prediction
    assert prediction["assessment_status"] == "manual_review_recommended"
    assert result["internal_damage_probability_calibrated"] is False
    assert result["has_internal_damage_detected"] is None
    assert result["binary_classification"]["label"] == "REVIEW_REQUIRED"
    # Building the public response must not mutate the caller's upstream dict.
    assert source_prediction["probability"] == 0.82
