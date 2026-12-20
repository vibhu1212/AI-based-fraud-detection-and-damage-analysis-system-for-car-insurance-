"""Deterministic arithmetic for caller-supplied repair quotations.

This component validates and totals a workshop/OEM quote already obtained by a
human. It does not infer market prices, repairability, coverage, depreciation,
or claim settlement from image detections.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Iterable

CENT = Decimal("0.01")
MAX_LINE_AMOUNT = Decimal("100000000")


class QuoteValidationError(ValueError):
    """A quote is incomplete, inconsistent, or unsafe to total."""


def _money(value: Decimal | int | float | str, field: str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise QuoteValidationError(f"{field} must be a decimal amount") from exc
    if not amount.is_finite() or amount < 0 or amount > MAX_LINE_AMOUNT:
        raise QuoteValidationError(f"{field} is outside the supported nonnegative range")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class QuoteLine:
    line_id: str
    description: str
    category: str
    quantity: Decimal | int | float | str
    unit_price: Decimal | int | float | str
    tax_rate_pct: Decimal | int | float | str = "0"
    source_reference: str = ""


@dataclass(frozen=True)
class RepairQuote:
    quote_reference: str
    provider_name: str
    issued_on: date
    currency: str
    vehicle_variant: str
    lines: Iterable[QuoteLine]
    source_reference: str
    valid_until: date | None = None


def calculate_repair_quote(quote: RepairQuote) -> dict:
    """Validate source metadata and calculate a quote without policy deductions."""
    required = {
        "quote_reference": quote.quote_reference,
        "provider_name": quote.provider_name,
        "vehicle_variant": quote.vehicle_variant,
        "source_reference": quote.source_reference,
    }
    missing = [key for key, value in required.items() if not str(value).strip()]
    if missing:
        raise QuoteValidationError(f"Missing quote provenance: {', '.join(missing)}")
    if not isinstance(quote.issued_on, date) or isinstance(quote.issued_on, datetime):
        raise QuoteValidationError("Quote issue date must be a calendar date")
    if quote.valid_until is not None and (
        not isinstance(quote.valid_until, date) or isinstance(quote.valid_until, datetime)
    ):
        raise QuoteValidationError("Quote expiry must be a calendar date")
    if str(quote.currency or "").strip().upper() != "INR":
        raise QuoteValidationError("Only INR quotations are supported")
    if quote.issued_on > date.today():
        raise QuoteValidationError("Quote issue date cannot be in the future")
    if quote.valid_until is not None and quote.valid_until < date.today():
        raise QuoteValidationError("Quote has expired; obtain a current quotation")

    lines = list(quote.lines)
    if not lines:
        raise QuoteValidationError("At least one priced quote line is required")
    if len(lines) > 500:
        raise QuoteValidationError("A quote may contain at most 500 line items")

    seen_ids: set[str] = set()
    normalized = []
    subtotal = Decimal("0.00")
    tax_total = Decimal("0.00")
    for line in lines:
        line_id = str(line.line_id or "").strip()
        description = str(line.description or "").strip()
        category = str(line.category or "").strip()
        line_source = str(line.source_reference or "").strip()
        quote_source = str(quote.source_reference or "").strip()
        if not line_id or line_id in seen_ids:
            raise QuoteValidationError("Quote line IDs must be nonempty and unique")
        seen_ids.add(line_id)
        if not description or not category:
            raise QuoteValidationError(f"Quote line {line_id} needs a description and category")
        if not line_source and not quote_source:
            raise QuoteValidationError(f"Quote line {line_id} has no traceable source")

        try:
            quantity = Decimal(str(line.quantity))
        except (InvalidOperation, ValueError) as exc:
            raise QuoteValidationError(f"{line_id}.quantity must be decimal") from exc
        if not quantity.is_finite() or quantity <= 0 or quantity > Decimal("100000"):
            raise QuoteValidationError(f"{line_id}.quantity is outside the supported positive range")
        unit_price = _money(line.unit_price, f"{line_id}.unit_price")
        tax_rate = _money(line.tax_rate_pct, f"{line_id}.tax_rate_pct")
        if quantity <= 0 or unit_price <= 0 or tax_rate > 100:
            raise QuoteValidationError(f"Quote line {line_id} has invalid quantity, price, or tax rate")
        amount = (quantity * unit_price).quantize(CENT, rounding=ROUND_HALF_UP)
        if amount > MAX_LINE_AMOUNT:
            raise QuoteValidationError(f"Quote line {line_id} exceeds the maximum amount")
        tax = (amount * tax_rate / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
        subtotal += amount
        tax_total += tax
        if subtotal > MAX_LINE_AMOUNT or tax_total > MAX_LINE_AMOUNT:
            raise QuoteValidationError("Quote subtotal or tax exceeds the supported amount")
        normalized.append({
            "line_id": line_id,
            "description": description,
            "category": category.lower(),
            "quantity": str(quantity),
            "unit_price_inr": str(unit_price),
            "amount_inr": str(amount),
            "tax_rate_pct": str(tax_rate),
            "tax_inr": str(tax),
            "source_reference": line_source or quote_source,
        })

    total = (subtotal + tax_total).quantize(CENT, rounding=ROUND_HALF_UP)
    return {
        "status": "supplied_quote_arithmetic",
        "provenance_status": "caller_supplied_not_independently_verified",
        "quote_reference": quote.quote_reference.strip(),
        "provider_name": quote.provider_name.strip(),
        "issued_on": quote.issued_on.isoformat(),
        "valid_until": quote.valid_until.isoformat() if quote.valid_until else None,
        "vehicle_variant": quote.vehicle_variant.strip(),
        "currency": "INR",
        "source_reference": quote.source_reference.strip(),
        "line_items": normalized,
        "subtotal_inr": str(subtotal.quantize(CENT, rounding=ROUND_HALF_UP)),
        "tax_inr": str(tax_total.quantize(CENT, rounding=ROUND_HALF_UP)),
        "quote_total_inr": str(total),
        "claim_settlement_ready": False,
        "policy_deductions_applied": False,
        "notes": [
            "This is arithmetic on caller-supplied quotation data; the referenced document/provider has not been independently authenticated.",
            "Coverage, depreciation, deductibles, exclusions, and payable settlement require policy review.",
        ],
    }
