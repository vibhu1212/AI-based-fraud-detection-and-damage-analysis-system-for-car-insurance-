from app.services.indicative_repair_estimator import (
    estimate_indicative_repair_ranges,
    m5_review_scope_items,
)


def test_known_damage_labels_receive_broad_public_guide_ranges():
    result = estimate_indicative_repair_ranges([
        {"damage_type": "dent", "part_name": "rear_bumper"},
        {"damage_type": "tire_flat", "part_name": "rear_left_wheel"},
    ])
    assert result["estimate_status"] == "indicative_range"
    assert result["estimated_range_inr"] == {"low_inr": 6500, "high_inr": 30000}
    assert result["priced_damage_count"] == 2
    assert result["price_guide_sources"]
    assert result["cost_breakdown"][0]["pricing_status"] == "indicative_range"


def test_unknown_or_variant_specific_parts_are_not_given_fake_zero_cost():
    result = estimate_indicative_repair_ranges([
        {"damage_type": "unknown_damage", "part_name": "unknown"},
        {"damage_type": "lamp broken", "part_name": "headlight"},
    ])
    assert result["estimated_range_inr"] is None
    assert result["unpriced_damage_count"] == 2
    assert all(item["estimated_low_inr"] is None for item in result["cost_breakdown"])


def test_low_confidence_detections_are_excluded_and_same_panel_is_not_double_counted():
    result = estimate_indicative_repair_ranges([
        {"damage_type": "dent", "part_name": "rear_bumper", "confidence": 0.8},
        {"damage_type": "crack", "part_name": "rear_bumper", "confidence": 0.7},
        {"damage_type": "dent", "part_name": "rear_bumper", "confidence": 0.12},
    ])
    assert result["estimated_range_inr"] == {"low_inr": 1000, "high_inr": 15000}
    assert result["priced_damage_count"] == 2
    assert result["cost_breakdown"][2]["pricing_status"] == "low_confidence_review"


def test_m5_candidates_become_distinct_unpriced_reviewer_quote_fields():
    items = m5_review_scope_items({
        "analyses": [{
            "damage_index": 2,
            "part_name": "rear_bumper",
            "damage_type": "dent",
            "risk_level": "HIGH",
            "internal_damage_probability": 0.55,
            "possible_internal_components": ["Crash Absorber", "Parking Sensors"],
        }, {
            "damage_index": 3,
            "part_name": "rear_bumper",
            "damage_type": "dent",
            "risk_level": "HIGH",
            "possible_internal_components": ["Crash Absorber"],
        }],
    })
    assert len(items) == 2
    assert {item["part"] for item in items} == {"Crash Absorber", "Parking Sensors"}
    assert all(item["source_module"] == "M5" for item in items)
    assert all(item["estimated_low_inr"] is None and item["estimated_high_inr"] is None for item in items)
    assert all(item["pricing_status"] == "m5_review_only_unpriced" for item in items)
