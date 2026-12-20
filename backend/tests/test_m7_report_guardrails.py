from app.services.report_generator_enhanced import ReportGeneratorEnhanced


def test_m7_never_approves_or_rejects_from_unvalidated_module_scores():
    report = ReportGeneratorEnhanced(openrouter_api_key=None)

    for fraud in (None, {"fraud_score": 0.99}, {"fraud_score": 0.01}):
        decision, reason = report._calculate_decision_and_reason(
            quality_gate={"passed": True},
            fraud_data=fraud,
            severity={"severity_level": "minor"},
            cost_estimate={"adjusted_total": 100},
        )
        assert decision == "DRAFT_REQUIRES_HUMAN_REVIEW"
        assert "does not determine" in reason


def test_m7_hides_unverified_cost_numbers_and_labels_internal_risk():
    generator = ReportGeneratorEnhanced()
    result = generator._build_report(
        quality_gate={"passed": True, "quality_decision": "review_recommended"},
        vehicle_id={"vehicle_type": "CAR"},
        parts=[],
        damages=[],
        severity={"severity_level": "minor"},
        cost_estimate={"adjusted_total": 12500, "cost_breakdown": [{"total_cost": 12500}]},
        volume_data={
            "status": "success",
            "vehicle_level_internal_damage_risk": 0.8,
        },
    )

    sections = result["sections"]
    assert sections["cost_estimation"]["total_cost"] is None
    assert sections["cost_estimation"]["breakdown"] == []
    assert sections["cost_estimation"]["claim_settlement_ready"] is False
    assert sections["volume_quantification"]["probability_calibrated"] is False
    assert sections["volume_quantification"]["vehicle_risk_index"] == 0.8
    assert result["overall_assessment"]["estimated_cost"] is None


def test_m7_template_does_not_call_candidate_regions_confirmed_damage_or_price():
    generator = ReportGeneratorEnhanced()
    summary = generator._generate_template_summary(
        [{"damage_type": "dent"}],
        {"severity_level": "moderate"},
        {"adjusted_total": 12000},
        {"vehicle_type": "CAR"},
    )

    assert "candidate damage region" in summary
    assert "No verified repair or settlement amount" in summary
    assert "severity markup" not in summary.lower()
    assert "not confirmed" in summary
    assert generator._get_recommendation_level({}, 0) == "SURVEYOR_REVIEW_REQUIRED"


def test_m7_unvalidated_llm_path_stays_disabled_even_when_key_is_present():
    generator = ReportGeneratorEnhanced(openrouter_api_key="configured-but-not-used")
    assert generator.llm_enabled is False
