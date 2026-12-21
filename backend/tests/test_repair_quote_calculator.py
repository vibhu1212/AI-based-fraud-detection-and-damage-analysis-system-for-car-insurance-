from datetime import date

import pytest

from app.services.repair_quote import (
    QuoteValidationError,
    calculate_repair_quote,
    calculate_repair_quote_range,
)


def quote(reference: str, source: str, price: str, *, variant: str = "Kia Carens 2025"):
    return {
        "quote_reference": reference,
        "provider_name": f"Workshop {reference}",
        "issued_on": date.today().isoformat(),
        "valid_until": None,
        "currency": "INR",
        "vehicle_variant": variant,
        "source_reference": source,
        "lines": [{
            "line_id": "rear-bumper-repair",
            "description": "Surveyor-confirmed rear bumper repair",
            "category": "labour",
            "quantity": "1",
            "unit_price": price,
            "tax_rate_pct": "18",
        }],
    }


def test_quote_total_uses_decimal_currency_rounding_and_preserves_provenance():
    result = calculate_repair_quote(quote("Q1", "doc:1", "1000.05"))
    assert result["subtotal_inr"] == "1000.05"
    assert result["tax_inr"] == "180.01"
    assert result["quote_total_inr"] == "1180.06"
    assert result["provenance_status"] == "caller_supplied_not_independently_verified"
    assert result["claim_settlement_ready"] is False


def test_two_independent_quotes_produce_observed_range_for_matching_scope():
    result = calculate_repair_quote_range([
        quote("Q1", "doc:1", "1000"),
        quote("Q2", "doc:2", "1500"),
    ])
    assert result["observed_quote_range_inr"] == {"low_inr": "1180.00", "high_inr": "1770.00"}
    assert result["range_basis"] == "observed_current_reviewer_supplied_quotes"


def test_one_quote_does_not_claim_a_market_range():
    result = calculate_repair_quote_range([quote("Q1", "doc:1", "1000")])
    assert result["observed_quote_range_inr"] is None
    assert result["estimate_status"] == "single_source_quote_only"


@pytest.mark.parametrize("mutation, message", [
    (lambda q: q.update(source_reference=""), "provenance"),
    (lambda q: q.update(valid_until="2000-01-01"), "expired"),
    (lambda q: q.update(currency="USD"), "INR"),
])
def test_invalid_quote_is_rejected(mutation, message):
    item = quote("Q1", "doc:1", "1000")
    mutation(item)
    with pytest.raises(QuoteValidationError, match=message):
        calculate_repair_quote(item)


def test_range_rejects_variant_or_scope_mismatch():
    with pytest.raises(QuoteValidationError, match="same vehicle variant"):
        calculate_repair_quote_range([
            quote("Q1", "doc:1", "1000"),
            quote("Q2", "doc:2", "1200", variant="Other model 2025"),
        ])
    second = quote("Q2", "doc:2", "1200")
    second["lines"][0]["line_id"] = "different-repair"
    with pytest.raises(QuoteValidationError, match="same repair line IDs"):
        calculate_repair_quote_range([quote("Q1", "doc:1", "1000"), second])
