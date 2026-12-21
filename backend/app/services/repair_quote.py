"""Exact arithmetic for workshop/OEM repair quotes supplied by a reviewer."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Mapping, Sequence

CENT = Decimal("0.01")
MAX_AMOUNT = Decimal("100000000")


class QuoteValidationError(ValueError):
    """A submitted quote is incomplete or internally inconsistent."""


def _decimal(value: Any, name: str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise QuoteValidationError(f"{name} must be a decimal number") from exc
    if not amount.is_finite():
        raise QuoteValidationError(f"{name} must be finite")
    return amount


def _calendar_date(value: Any, name: str, *, optional: bool = False) -> date | None:
    if value is None and optional:
        return None
    if isinstance(value, datetime):
        raise QuoteValidationError(f"{name} must be a calendar date")
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise QuoteValidationError(f"{name} must be an ISO calendar date") from exc


def calculate_repair_quote(quote: Mapping[str, Any]) -> dict[str, Any]:
    """Total user-supplied INR quote lines; never infer prices or settlement."""
    required = ("quote_reference", "provider_name", "vehicle_variant", "source_reference")
    missing = [name for name in required if not str(quote.get(name, "")).strip()]
    if missing:
        raise QuoteValidationError(f"Missing quote provenance: {', '.join(missing)}")
    if str(quote.get("currency", "")).strip().upper() != "INR":
        raise QuoteValidationError("Only INR quotations are supported")

    issued_on = _calendar_date(quote.get("issued_on"), "Quote issue date")
    valid_until = _calendar_date(quote.get("valid_until"), "Quote expiry", optional=True)
    assert issued_on is not None
    if issued_on > date.today():
        raise QuoteValidationError("Quote issue date cannot be in the future")
    if valid_until is not None and valid_until < date.today():
        raise QuoteValidationError("Quote has expired; obtain a current quotation")

    lines = list(quote.get("lines") or [])
    if not lines:
        raise QuoteValidationError("At least one priced quote line is required")
    if len(lines) > 500:
        raise QuoteValidationError("A quote may contain at most 500 line items")

    line_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    subtotal = Decimal("0.00")
    taxes = Decimal("0.00")
    for index, line in enumerate(lines, start=1):
        line_id = str(line.get("line_id", "")).strip()
        description = str(line.get("description", "")).strip()
        category = str(line.get("category", "")).strip().lower()
        source = str(line.get("source_reference") or quote.get("source_reference") or "").strip()
        if not line_id or line_id in line_ids:
            raise QuoteValidationError("Quote line IDs must be nonempty and unique")
        line_ids.add(line_id)
        if not description or not category:
            raise QuoteValidationError(f"Quote line {line_id or index} needs a description and category")
        if not source:
            raise QuoteValidationError(f"Quote line {line_id or index} has no traceable source")

        quantity = _decimal(line.get("quantity"), f"{line_id}.quantity")
        unit_price = _decimal(line.get("unit_price"), f"{line_id}.unit_price")
        tax_rate = _decimal(line.get("tax_rate_pct", 0), f"{line_id}.tax_rate_pct")
        if quantity <= 0 or quantity > Decimal("100000"):
            raise QuoteValidationError(f"{line_id}.quantity is outside the supported positive range")
        if unit_price <= 0 or unit_price > MAX_AMOUNT:
            raise QuoteValidationError(f"{line_id}.unit_price is outside the supported positive range")
        if tax_rate < 0 or tax_rate > 100:
            raise QuoteValidationError(f"{line_id}.tax_rate_pct must be between 0 and 100")

        amount = (quantity * unit_price).quantize(CENT, rounding=ROUND_HALF_UP)
        tax = (amount * tax_rate / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
        subtotal += amount
        taxes += tax
        if subtotal > MAX_AMOUNT or taxes > MAX_AMOUNT:
            raise QuoteValidationError("Quote subtotal or tax exceeds the supported amount")
        normalized.append({
            "line_id": line_id,
            "description": description,
            "category": category,
            "quantity": str(quantity),
            "unit_price_inr": str(unit_price.quantize(CENT, rounding=ROUND_HALF_UP)),
            "amount_inr": str(amount),
            "tax_rate_pct": str(tax_rate),
            "tax_inr": str(tax),
            "source_reference": source,
        })

    return {
        "status": "supplied_quote_arithmetic",
        "estimate_status": "quote_total_calculated",
        "provenance_status": "caller_supplied_not_independently_verified",
        "quote_reference": str(quote["quote_reference"]).strip(),
        "provider_name": str(quote["provider_name"]).strip(),
        "issued_on": issued_on.isoformat(),
        "valid_until": valid_until.isoformat() if valid_until else None,
        "vehicle_variant": str(quote["vehicle_variant"]).strip(),
        "currency": "INR",
        "source_reference": str(quote["source_reference"]).strip(),
        "line_items": normalized,
        "subtotal_inr": str(subtotal.quantize(CENT, rounding=ROUND_HALF_UP)),
        "tax_inr": str(taxes.quantize(CENT, rounding=ROUND_HALF_UP)),
        "quote_total_inr": str((subtotal + taxes).quantize(CENT, rounding=ROUND_HALF_UP)),
        "claim_settlement_ready": False,
        "policy_deductions_applied": False,
        "notes": [
            "This total is arithmetic on reviewer-supplied quote lines; the provider and document have not been independently authenticated.",
            "Coverage, depreciation, deductibles, exclusions, and payable settlement require policy and surveyor review.",
        ],
    }


def calculate_repair_quote_range(quotes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare sourced quotes only when they price the same repair scope."""
    if not quotes:
        raise QuoteValidationError("At least one current source-linked quotation is required")
    if len(quotes) > 10:
        raise QuoteValidationError("At most 10 quotations can be compared")

    results = [calculate_repair_quote(quote) for quote in quotes]
    variants = {result["vehicle_variant"].strip().casefold() for result in results}
    if len(variants) != 1:
        raise QuoteValidationError("Compared quotations must identify the same vehicle variant")
    quote_references = [result["quote_reference"].strip().casefold() for result in results]
    if len(set(quote_references)) != len(quote_references):
        raise QuoteValidationError("Compared quotations need distinct quote references")
    scope_sets = [
        {line["line_id"] for line in result["line_items"]}
        for result in results
    ]
    if any(scope != scope_sets[0] for scope in scope_sets[1:]):
        raise QuoteValidationError("Compared quotations must contain the same repair line IDs")

    distinct_sources = {result["source_reference"].strip().casefold() for result in results}
    totals = [Decimal(result["quote_total_inr"]) for result in results]
    has_range = len(results) >= 2 and len(distinct_sources) >= 2
    range_values = {
        "low_inr": str(min(totals).quantize(CENT, rounding=ROUND_HALF_UP)),
        "high_inr": str(max(totals).quantize(CENT, rounding=ROUND_HALF_UP)),
    } if has_range else None

    return {
        "status": "supplied_quote_comparison" if has_range else "single_supplied_quote",
        "estimate_status": "source_quote_range_available" if has_range else "single_source_quote_only",
        "range_basis": "observed_current_reviewer_supplied_quotes" if has_range else "insufficient_sources_for_market_range",
        "currency": "INR",
        "vehicle_variant": results[0]["vehicle_variant"],
        "source_count": len(distinct_sources),
        "quote_count": len(results),
        "observed_quote_range_inr": range_values,
        "quotes": results,
        "claim_settlement_ready": False,
        "policy_deductions_applied": False,
        "notes": [
            "The range is the low-to-high total among supplied quotations for matching line IDs; it is not a statistical market-price interval.",
            "Quote provider and document authenticity have not been independently verified.",
            "Coverage, depreciation, deductibles, exclusions, and payable settlement require policy and surveyor review.",
        ],
    }
