from app.services.cost_estimator_v3 import CostEstimatorV3, EnhancedCostEstimator, VehicleInfo


def _estimator_with_fixed_base(total=10000):
    estimator = CostEstimatorV3.__new__(CostEstimatorV3)
    estimator.estimate = lambda *_args, **_kwargs: {
        "total_cost": float(total),
        "notes": ["base estimate"],
    }
    return estimator


def test_m6_never_adds_cost_for_unvalidated_m5_internal_risk():
    estimator = _estimator_with_fixed_base()
    result = estimator.estimate_with_severity(
        "CAR",
        [{"damage_type": "dent", "confidence": 0.9}],
        {"severity_level": "severe", "severity_score": 0.9},
        internal_damage_data={"vehicle_level_internal_damage_risk": 0.99},
    )

    assert result["adjusted_total"] is None
    assert result["base_total"] is None
    assert result["internal_damage_markup"] == 0
    assert result["severity_markup"] == 0
    assert result["internal_damage_risk_index"] == 0.99
    assert result["internal_damage_risk_semantics"] == "uncalibrated_heuristic_priority_index_not_probability"
    assert result["estimate_status"] == "unavailable"
    assert result["claim_settlement_ready"] is False


def test_m6_severity_does_not_apply_arbitrary_cost_multiplier():
    estimator = _estimator_with_fixed_base(total=1000)
    minor = estimator.estimate_with_severity("CAR", [], {"severity_level": "minor"})
    totalled = estimator.estimate_with_severity("CAR", [], {"severity_level": "totalled"})

    assert minor["adjusted_total"] is totalled["adjusted_total"] is None
    assert minor["severity_markup_percent"] == totalled["severity_markup_percent"] == 0


def test_m6_unknown_damage_label_is_left_unpriced():
    estimator = CostEstimatorV3.__new__(CostEstimatorV3)
    result = estimator.estimate(
        "CAR",
        [{"damage_type": "unknown_damage", "confidence": 0.99, "area_percentage": 5}],
    )

    assert result["total_cost"] is None
    assert result["unpriced_damage_count"] == 1
    assert result["estimate_status"] == "unavailable"
    assert result["cost_breakdown"][0]["total_cost"] is None
    assert result["cost_breakdown"][0]["status"] == "unpriced_requires_current_source_quote"


def test_m6_does_not_discount_repair_value_by_detector_confidence():
    estimator = CostEstimatorV3.__new__(CostEstimatorV3)
    high = estimator.estimate("CAR", [{"damage_type": "dent", "confidence": 0.95, "area_percentage": 4}])
    low = estimator.estimate("CAR", [{"damage_type": "dent", "confidence": 0.20, "area_percentage": 4}])

    assert high["total_cost"] is low["total_cost"] is None
    assert high["cost_breakdown"][0]["total_cost"] is None
    assert "No monetary repair-price estimate was produced." in low["notes"]


def test_m6_unknown_database_cost_does_not_receive_fabricated_fallback():
    estimator = EnhancedCostEstimator()
    estimate = estimator.estimate_damage_cost(
        "unlisted-component-damage",
        "moderate",
        VehicleInfo(brand="Unknown"),
    )

    assert estimate.estimate_status == "unavailable"
    assert estimate.breakdown.total_with_gst == 0
    assert any("no current, vehicle-specific quote provenance" in warning for warning in estimate.warnings)
    assert estimate.to_dict()["breakdown"] is None


def test_legacy_preview_estimator_never_exposes_generic_table_totals():
    estimator = EnhancedCostEstimator()
    estimate = estimator.estimate_damage_cost(
        "front-bumper-dent",
        "moderate",
        VehicleInfo(brand="Maruti Suzuki", model="Swift"),
    )
    assert estimate.estimate_status == "unavailable"
    assert estimate.to_dict()["breakdown"] is None
    assert estimate.to_dict()["base_costs"] is None


def test_m6_depreciation_is_not_inferred_from_age_without_policy_basis():
    estimator = EnhancedCostEstimator()
    from app.services.cost_estimator_v3 import CostBreakdown

    breakdown = CostBreakdown(total_with_gst=10000)
    estimator._apply_depreciation(breakdown, vehicle_age_years=8)

    assert breakdown.depreciation_percent == 0
    assert breakdown.depreciation_amount == 0
    assert breakdown.claim_settlement_estimate == 10000
