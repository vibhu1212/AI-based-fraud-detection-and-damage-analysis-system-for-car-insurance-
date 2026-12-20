"""M6 quote arithmetic, provenance, access, and no-fabrication guards."""

from datetime import date, timedelta
from pathlib import Path
import sys
from decimal import Decimal
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modules.m6_cost.quote_engine import (
    QuoteLine,
    QuoteValidationError,
    RepairQuote,
    calculate_repair_quote,
)


def _quote(lines=None):
    return RepairQuote(
        quote_reference="Q-2026-1001",
        provider_name="Authorized Workshop",
        issued_on=date.today(),
        currency="INR",
        vehicle_variant="Vehicle make/model/variant/year",
        lines=lines or [
            QuoteLine("p-1", "Bumper cover", "part", "2", "1200.00", "18"),
            QuoteLine("l-1", "Panel labour", "labour", "3", "500", "18"),
        ],
        source_reference="https://workshop.example/quote/Q-2026-1001",
    )


def test_quote_engine_totals_source_backed_lines_with_decimal_arithmetic():
    result = calculate_repair_quote(_quote())

    assert result["subtotal_inr"] == "3900.00"
    assert result["tax_inr"] == "702.00"
    assert result["quote_total_inr"] == "4602.00"
    assert result["claim_settlement_ready"] is False
    assert result["policy_deductions_applied"] is False
    assert result["provenance_status"] == "caller_supplied_not_independently_verified"
    assert len(result["line_items"]) == 2


def test_quote_engine_rejects_missing_traceable_quote_source():
    quote = _quote()
    quote = RepairQuote(**{**quote.__dict__, "source_reference": ""})
    with pytest.raises(QuoteValidationError, match="provenance"):
        calculate_repair_quote(quote)


def test_quote_engine_rejects_duplicate_line_ids_and_invalid_tax():
    duplicate = QuoteLine("same", "part", "part", 1, 100)
    with pytest.raises(QuoteValidationError, match="unique"):
        calculate_repair_quote(_quote([duplicate, duplicate]))

    bad_tax = QuoteLine("tax", "part", "part", 1, 100, 101)
    with pytest.raises(QuoteValidationError, match="tax rate"):
        calculate_repair_quote(_quote([bad_tax]))

    whitespace_duplicate = [
        QuoteLine("same", "part A", "part", 1, 100),
        QuoteLine(" same ", "part B", "part", 1, 100),
    ]
    with pytest.raises(QuoteValidationError, match="unique"):
        calculate_repair_quote(_quote(whitespace_duplicate))


def test_quote_engine_rejects_future_issue_date():
    quote = _quote()
    quote = RepairQuote(**{**quote.__dict__, "issued_on": date.today() + timedelta(days=1)})
    with pytest.raises(QuoteValidationError, match="future"):
        calculate_repair_quote(quote)


def test_quote_engine_preserves_fractional_labor_quantity():
    quote = _quote([QuoteLine("l-1", "Panel labour", "labour", "0.25", "1000", "18")])
    result = calculate_repair_quote(quote)
    assert result["line_items"][0]["quantity"] == "0.25"
    assert result["subtotal_inr"] == "250.00"
    assert result["tax_inr"] == "45.00"


def test_quote_engine_rejects_expired_quotes():
    quote = _quote()
    quote = RepairQuote(**{**quote.__dict__, "valid_until": date.today() - timedelta(days=1)})
    with pytest.raises(QuoteValidationError, match="expired"):
        calculate_repair_quote(quote)


def test_quote_engine_rejects_malformed_dates_and_line_fields():
    quote = _quote()
    malformed_date = RepairQuote(**{**quote.__dict__, "issued_on": "2026-12-01"})
    with pytest.raises(QuoteValidationError, match="calendar date"):
        calculate_repair_quote(malformed_date)

    malformed_line = QuoteLine("line-1", None, "part", 1, 100)
    with pytest.raises(QuoteValidationError, match="description and category"):
        calculate_repair_quote(_quote([malformed_line]))


def test_claim_icve_access_is_scoped_to_customer_owner_surveyor_or_admin():
    from app.api.icve import _require_claim_read_access
    from app.models.enums import UserRole
    from fastapi import HTTPException

    claim = SimpleNamespace(customer_id="customer-1", assigned_surveyor_id="surveyor-1")
    _require_claim_read_access(claim, SimpleNamespace(role=UserRole.CUSTOMER, id="customer-1"))
    _require_claim_read_access(claim, SimpleNamespace(role=UserRole.SURVEYOR, id="surveyor-1"))
    _require_claim_read_access(claim, SimpleNamespace(role=UserRole.ADMIN, id="admin-1"))
    with pytest.raises(HTTPException) as error:
        _require_claim_read_access(claim, SimpleNamespace(role=UserRole.CUSTOMER, id="other"))
    assert error.value.status_code == 403


def test_legacy_icve_task_is_non_mutating_and_never_satisfies_lock(monkeypatch):
    from app.tasks import icve_calculation_v2

    monkeypatch.setattr(
        icve_calculation_v2,
        "SessionLocal",
        lambda: pytest.fail("disabled valuation task must not open or mutate the claim database"),
    )
    result = icve_calculation_v2.calculate_icve_v2("claim-123")
    assert result["status"] == "unavailable"
    assert result["claim_settlement_ready"] is False
    assert result["p0_lock_changed"] is False


def test_legacy_vehicle_and_damage_mappers_do_not_invent_defaults():
    from app.tasks.icve_calculation_v2 import (
        extract_vehicle_info_from_claim,
        map_damage_type_to_cost_db,
    )

    class Query:
        def filter(self, *_args, **_kwargs):
            return self

        def first(self):
            return None

    class DB:
        def query(self, *_args, **_kwargs):
            return Query()

    claim = SimpleNamespace(id="claim-1", policy_id="policy-missing")
    with pytest.raises(ValueError, match="vehicle identity is unavailable"):
        extract_vehicle_info_from_claim(claim, DB())
    assert map_damage_type_to_cost_db("new-unmapped-class") == "unknown"
