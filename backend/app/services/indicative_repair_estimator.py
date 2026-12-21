"""Broad India-market repair ranges for the M6 initial display.

These are public-market guide ranges, not vehicle-specific quotes. They are
kept separate from quote arithmetic and claim settlement calculations.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping, Sequence
import re


PRICE_GUIDE_SOURCES = [
    {
        "name": "Spinny India dent and scratch repair guide",
        "url": "https://www.spinny.com/blog/car-dent-scratch-repair-cost-in-india/",
        "used_for": "scratch and dent repair ranges",
    },
    {
        "name": "Hoora India panel denting and painting guide",
        "url": "https://hoora.in/blog/car-denting-and-painting-cost-in-india/",
        "used_for": "panel repair and paint ranges",
    },
    {
        "name": "Tyre Kart 205/65 R16 India price listing",
        "url": "https://www.tyrekart.in/car-tyres",
        "used_for": "indicative passenger-vehicle tyre price range",
    },
]

# Broad public-listing bands (INR per detected repair region). They deliberately
# do not encode inferred OEM replacement cost or hidden structural damage.
_RANGES: dict[str, tuple[int, int, str]] = {
    "scratch": (500, 3500, "scratch polish or localized repair"),
    "paint_damage": (1500, 8500, "minor paint work through panel repair and repaint"),
    "surface_damage": (1500, 8500, "minor paint work through panel repair and repaint"),
    "dent": (1000, 15000, "minor dent repair through larger panel dent and repaint"),
    "tire_flat": (5500, 15000, "one passenger-car tyre; exact tyre size and brand unknown"),
    "crack": (2000, 15000, "localized crack repair; component and repairability unconfirmed"),
    "replacement_required": (12000, 60000, "heavy panel repair/replacement guide band; exact part unconfirmed"),
    "complete_damage": (12000, 60000, "heavy panel repair/replacement guide band; exact part unconfirmed"),
}

_BUMPER_PART_TOKENS = ("bumper",)
MIN_ESTIMATE_CONFIDENCE = 0.30


def _range_for(damage: Mapping[str, Any]) -> tuple[int, int, str] | None:
    raw_type = str(damage.get("damage_type") or damage.get("damage_class") or "").strip().lower()
    part = str(damage.get("part_name") or damage.get("part") or "").strip().lower()
    normalized = raw_type.replace(" ", "_").replace("-", "_")
    base = _RANGES.get(normalized)
    if base:
        return base
    if "glass" in normalized or "windshield" in normalized or "lamp" in normalized or "light" in normalized:
        return None
    if "crack" in normalized and any(token in part for token in _BUMPER_PART_TOKENS):
        return (1500, 8500, "bumper crack repair through repair and repaint")
    # Unknown detector labels are not converted to a default monetary amount.
    return None


def estimate_indicative_repair_ranges(
    damages: Sequence[Mapping[str, Any]], vehicle_type: str = "CAR"
) -> dict[str, Any]:
    """Return a broad initial estimate and provenance for each damage region."""
    items: list[dict[str, Any]] = []
    panel_ranges: dict[str, list[tuple[int, int]]] = {}
    for index, damage in enumerate(damages, start=1):
        result = _range_for(damage)
        damage_type = str(damage.get("damage_type") or damage.get("damage_class") or "unclassified damage")
        part = str(damage.get("part_name") or damage.get("part") or "unconfirmed component")
        confidence_value = damage.get("confidence")
        confidence = 1.0 if confidence_value is None else float(confidence_value)
        if result and confidence < MIN_ESTIMATE_CONFIDENCE:
            result = None
            rationale = f"Model confidence {confidence:.0%} is below the {MIN_ESTIMATE_CONFIDENCE:.0%} pricing threshold; reviewer confirmation required."
            pricing_status = "low_confidence_review"
        elif result:
            rationale = result[2]
            pricing_status = "indicative_range"
        else:
            rationale = "Exact component variant and repair-versus-replace scope are needed for a defensible range."
            pricing_status = "range_unavailable_pending_scope_review"
        item: dict[str, Any] = {
            "damage_index": index,
            "damage_type": damage_type,
            "part": part,
            "confidence": confidence_value,
            "area_percentage": damage.get("area_percentage"),
            "scope_status": "model_suggestion_requires_surveyor_confirmation",
            "description": f"Confirm repair or replacement scope for {part}: {damage_type}",
            "estimate_basis": "public_india_market_guide_range" if result else "no_supported_public_range_for_label",
        }
        if result:
            low, high, _ = result
            panel_key = part.strip().casefold()
            panel_ranges.setdefault(panel_key, []).append((low, high))
            item.update({
                "estimated_low_inr": low,
                "estimated_high_inr": high,
                "estimate_rationale": rationale,
                "pricing_status": pricing_status,
            })
        else:
            item.update({
                "estimated_low_inr": None,
                "estimated_high_inr": None,
                "estimate_rationale": rationale,
                "pricing_status": pricing_status,
            })
        items.append(item)

    priced = [item for item in items if item["estimated_low_inr"] is not None]
    # Multiple labels on one panel often describe overlapping detections of a
    # single repair. Use one low/high panel envelope instead of summing every
    # detection as if it required a separate repair.
    total = {
        "low_inr": sum(min(low for low, _ in panel) for panel in panel_ranges.values()),
        "high_inr": sum(max(high for _, high in panel) for panel in panel_ranges.values()),
    } if panel_ranges else None
    return {
        "estimate_status": "indicative_range" if priced else "range_unavailable",
        "range_basis": "broad_public_india_market_guides_not_vehicle_specific_quotes",
        "currency": "INR",
        "vehicle_type": vehicle_type,
        "as_of_date": date.today().isoformat(),
        "estimated_range_inr": total,
        "priced_damage_count": len(priced),
        "unpriced_damage_count": len(items) - len(priced),
        "cost_breakdown": items,
        "price_guide_sources": PRICE_GUIDE_SOURCES,
        "notes": [
            "Indicative guide ranges only; exact make/model/variant, city, workshop, part choice, GST treatment, and inspection can change the price.",
            "A model damage label does not establish whether a part should be repaired, painted, or replaced.",
            "Overlapping detections may describe the same repair and can make summed totals too high; surveyor review is required.",
            "The total groups multiple detections on one named panel into one panel range and excludes detections below 30% model confidence.",
            "This is not an insurer-approved repair amount or claim settlement.",
        ],
    }


def m5_review_scope_items(depth_result: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Turn M5's possible internal components into unpriced review-only rows."""
    if not isinstance(depth_result, Mapping):
        return []
    analyses = depth_result.get("analyses") or depth_result.get("per_damage") or []
    if not isinstance(analyses, Sequence) or isinstance(analyses, (str, bytes)):
        return []

    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for region_index, analysis in enumerate(analyses, start=1):
        if not isinstance(analysis, Mapping):
            continue
        components = analysis.get("possible_internal_components") or []
        if not isinstance(components, Sequence) or isinstance(components, (str, bytes)):
            continue
        part = str(analysis.get("part_name") or analysis.get("part") or "unconfirmed area")
        damage_type = str(analysis.get("damage_type") or "associated damage")
        prediction = analysis.get("internal_damage_prediction")
        prediction = prediction if isinstance(prediction, Mapping) else {}
        risk = str(analysis.get("risk_level") or prediction.get("risk_level", "UNSPECIFIED"))
        review_value = analysis.get("internal_damage_probability")
        if review_value is None:
            review_value = prediction.get("probability")
        for component in components:
            component_name = str(component).strip()
            if not component_name:
                continue
            key = (component_name.casefold(), part.casefold())
            if key in seen:
                continue
            seen.add(key)
            slug = re.sub(r"[^a-z0-9]+", "-", component_name.casefold()).strip("-") or str(len(items) + 1)
            items.append({
                "line_id": f"m5-{region_index}-{slug}"[:64],
                "damage_index": f"M5-{region_index}",
                "damage_type": "possible internal damage",
                "part": component_name,
                "associated_part": part,
                "associated_damage_type": damage_type,
                "source_module": "M5",
                "m5_risk_level": risk,
                "m5_review_index": review_value,
                "scope_status": "requires_physical_confirmation",
                "description": f"Physically inspect possible {component_name} damage near {part}; confirm before repair or replacement",
                "estimate_basis": "m5_review_candidate_unpriced",
                "estimated_low_inr": None,
                "estimated_high_inr": None,
                "pricing_status": "m5_review_only_unpriced",
                "estimate_rationale": "M5 flags a possible internal component for inspection. The image does not confirm damage or repair scope, so no cost is included until a reviewer confirms it and supplies a quote.",
            })
    return items
