"""
M5 — Enhanced Cost Estimation Service (Production-Grade v3)
Improvements over v2:
1. Realistic base costs (updated for 2026 Indian market)
2. Damage size factor (based on bbox area)
3. Labor cost inclusion (50-80% of parts cost)
4. Confidence weighting (reduce cost for low confidence detections)
5. Location-based pricing (bumper vs door vs hood)
6. Part criticality multiplier
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


# ============================================================================
# Data Classes (v2 Legacy & v3 Integration)
# ============================================================================

@dataclass
class VehicleInfo:
    """Vehicle information for cost estimation"""
    brand: str  # "Maruti Suzuki", "Hyundai", "BMW", etc.
    model: Optional[str] = None  # "Swift", "i20", etc.
    segment: str = "hatchback"  # Default to hatchback baseline
    age_years: float = 0.0  # For depreciation calculation
    paint_type: str = "standard_solid"  # "metallic", "pearl", etc.
    ex_showroom_price: Optional[int] = None  # For IDV calculation
    vehicle_type: str = "car"  # "motorbike_economy", "truck_light", etc.

    def __post_init__(self):
        """Normalize brand name for matching"""
        self.brand = self.brand.strip()


@dataclass
class CostBreakdown:
    """Detailed cost breakdown"""
    base_repair_cost: int = 0
    base_replace_cost: int = 0
    base_paint_cost: int = 0
    labor_cost: int = 0

    # After multipliers
    adjusted_repair_cost: int = 0
    adjusted_replace_cost: int = 0
    adjusted_paint_cost: int = 0
    adjusted_labor_cost: int = 0

    # Subtotals
    subtotal_parts: int = 0
    subtotal_labor: int = 0
    subtotal_before_gst: int = 0

    # GST
    gst_on_parts: int = 0
    gst_on_labor: int = 0
    total_gst: int = 0

    # Final
    total_with_gst: int = 0

    # Depreciation
    depreciation_percent: int = 0
    depreciation_amount: int = 0
    claim_settlement_estimate: int = 0


@dataclass
class MultipliersApplied:
    """Track all multipliers applied"""
    vehicle_segment: float = 1.0
    vehicle_type: float = 1.0
    brand: float = 1.0
    regional: float = 1.0
    workshop: float = 1.0
    paint_type: float = 1.0
    technology_variant: float = 1.0

    def get_combined_multiplier(self) -> float:
        """Calculate combined multiplier"""
        return (
            self.vehicle_segment *
            self.vehicle_type *
            self.brand *
            self.regional *
            self.workshop *
            self.paint_type *
            self.technology_variant
        )


@dataclass
class CostEstimate:
    """Complete cost estimate for a single damage"""
    damage_type: str
    severity: str

    # Base costs from database
    base_costs: Dict[str, Any] = field(default_factory=dict)

    # Labor
    labor_hours: float = 0.0
    labor_rate_per_hour: int = 500

    # Multipliers
    multipliers: MultipliersApplied = field(default_factory=MultipliersApplied)

    # Breakdown
    breakdown: CostBreakdown = field(default_factory=CostBreakdown)

    # Metadata
    location: str = "tier2_cities"
    workshop_type: str = "local_fka_garage"
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    estimate_status: str = "unavailable"

    # Timestamps
    estimated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        unavailable = self.estimate_status == "unavailable"
        return {
            "damage_type": self.damage_type,
            "severity": self.severity,
            "base_costs": None if unavailable else self.base_costs,
            "labor_hours": None if unavailable else self.labor_hours,
            "labor_rate_per_hour": None if unavailable else self.labor_rate_per_hour,
            "multipliers": asdict(self.multipliers),
            "breakdown": None if unavailable else asdict(self.breakdown),
            "location": self.location,
            "workshop_type": self.workshop_type,
            "notes": self.notes,
            "warnings": self.warnings,
            "estimate_status": self.estimate_status,
            "claim_settlement_ready": False,
            "pricing_source_status": "no_verified_vehicle_specific_quote_or_invoice_benchmark",
            "estimated_at": self.estimated_at
        }


# ============================================================================
# Legacy v2 Cost Estimator Base Class
# ============================================================================

class EnhancedCostEstimator:
    """
    Advanced cost estimation engine for Indian vehicle repairs
    """

    def __init__(self, cost_db_path: Optional[str] = None):
        """
        Initialize cost estimator
        """
        if cost_db_path is None:
            # Default path relative to this file
            base_path = Path(__file__).parent.parent.parent
            cost_db_path = base_path / "data" / "repair_costs_inr.json"

        self.cost_db = self._load_cost_database(cost_db_path)
        logger.info(f"Cost estimator database version {self.cost_db['metadata']['version']} loaded")

    def _load_cost_database(self, path: Path) -> Dict[str, Any]:
        """Load and validate cost database"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                db = json.load(f)

            # Validate required sections
            required_sections = [
                'metadata', 'vehicle_types', 'damage_costs',
                'labor_rates', 'severity_multipliers'
            ]

            for section in required_sections:
                if section not in db:
                    raise ValueError(f"Missing required section: {section}")

            return db

        except FileNotFoundError:
            logger.error(f"Cost database not found at {path}")
            # Return basic structure to avoid crashing if database is missing
            return {
                "metadata": {"version": "0.0-fallback", "last_updated": "2026-01-01"},
                "vehicle_types": {},
                "damage_costs": {},
                "labor_rates": {},
                "severity_multipliers": {}
            }
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in cost database: {e}")
            raise

    def estimate_damage_cost(
        self,
        damage_type: str,
        severity: str,
        vehicle_info: Any,
        location: str = "tier2_cities",
        workshop_type: str = "local_fka_garage",
        technology_variant: Optional[str] = None,
    ) -> CostEstimate:
        """Fail closed: generic table values are not verified repair quotations."""
        _ = vehicle_info, technology_variant
        estimate = CostEstimate(
            damage_type=damage_type,
            severity=severity,
            location=location,
            workshop_type=workshop_type,
        )
        estimate.estimate_status = "unavailable"
        estimate.warnings.extend([
            "Automated monetary estimate unavailable: the local reference table has no current, vehicle-specific quote provenance.",
            "Provide a current source-linked workshop/OEM quotation and have a surveyor confirm repair scope.",
        ])
        return estimate

    def _get_base_costs(self, damage_type: str, severity: str) -> Dict[str, Any]:
        """Get base costs from database"""
        damage_costs = self.cost_db.get('damage_costs', {})

        if damage_type not in damage_costs:
            # Try to find similar damage type
            similar = self._find_similar_damage_type(damage_type)
            if similar:
                logger.warning(f"Damage type '{damage_type}' not found, using '{similar}'")
                damage_type = similar
            else:
                raise ValueError(f"Unknown damage type: {damage_type}")

        damage_data = damage_costs[damage_type]

        if severity not in damage_data:
            raise ValueError(f"Unknown severity '{severity}' for damage '{damage_type}'")

        severity_data = damage_data[severity]

        quoted_values = [
            severity_data.get("repair", 0),
            severity_data.get("replace", 0),
            severity_data.get("paint", 0),
        ]
        if not any(isinstance(value, (int, float)) and value > 0 for value in quoted_values):
            raise ValueError(f"No positive repair/replace/paint price for {damage_type}/{severity}")

        # Extract costs
        base_costs = {
            'repair': severity_data.get('repair', 0),
            'replace': severity_data.get('replace', 0),
            'paint': severity_data.get('paint', 0),
            'labor_hours': severity_data.get('labor_hours', 0),
            'total_estimate': severity_data.get('total_estimate', 0),
            'part': damage_data.get('part', 'unknown'),
            'display_name': damage_data.get('display_name', damage_type)
        }

        return base_costs

    def _find_similar_damage_type(self, damage_type: str) -> Optional[str]:
        """Find similar damage type in database (fuzzy matching)"""
        damage_costs = self.cost_db.get('damage_costs', {})
        damage_type_lower = damage_type.lower().replace('_', '-')

        # Normalize spelling, but do not fuzzy-match unrelated damage names.
        for key in damage_costs.keys():
            normalized_key = str(key).strip().lower().replace("_", "-").replace(" ", "-")
            if normalized_key == damage_type_lower.replace(" ", "-"):
                return key

        return None

    def _get_labor_rate(self, base_costs: Dict[str, Any]) -> int:
        """Determine appropriate labor rate based on repair type"""
        labor_rates = self.cost_db.get('labor_rates', {})

        # Determine labor type
        if base_costs.get('replace', 0) > 0:
            return labor_rates.get('replace', {}).get('rate_per_hour', 800)
        elif base_costs.get('paint', 0) > 0:
            return labor_rates.get('paint', {}).get('rate_per_hour', 600)
        else:
            return labor_rates.get('repair', {}).get('rate_per_hour', 500)

    def _calculate_multipliers(
        self,
        vehicle_info: VehicleInfo,
        location: str,
        workshop_type: str,
        damage_type: str,
        technology_variant: Optional[str]
    ) -> MultipliersApplied:
        """Calculate all applicable multipliers"""
        multipliers = MultipliersApplied()

        # 1. Vehicle segment multiplier
        multipliers.vehicle_segment = self._get_vehicle_segment_multiplier(vehicle_info.segment)

        # 2. Vehicle type multiplier
        multipliers.vehicle_type = self._get_vehicle_type_multiplier(vehicle_info.vehicle_type)

        # 3. Brand multiplier
        multipliers.brand = self._get_brand_multiplier(vehicle_info.brand)

        # 4. Regional multiplier
        multipliers.regional = self._get_regional_multiplier(location)

        # 5. Workshop type multiplier
        multipliers.workshop = self._get_workshop_multiplier(workshop_type)

        # 6. Paint type multiplier
        multipliers.paint_type = self._get_paint_type_multiplier(vehicle_info.paint_type)

        # 7. Technology variant multiplier (if applicable)
        if technology_variant:
            multipliers.technology_variant = self._get_technology_variant_multiplier(
                damage_type, technology_variant
            )

        return multipliers

    def _get_vehicle_segment_multiplier(self, segment: str) -> float:
        """Get multiplier based on vehicle segment"""
        segments = self.cost_db.get('vehicle_segments', {})
        if segment in segments:
            return segments[segment].get('base_multiplier', 1.0)
        return 1.0

    def _get_vehicle_type_multiplier(self, vehicle_type: str) -> float:
        """Get multiplier based on vehicle type"""
        vehicle_types = self.cost_db.get('vehicle_types', {})
        if vehicle_type in vehicle_types:
            return vehicle_types[vehicle_type].get('base_multiplier', 1.0)
        return 1.0

    def _get_brand_multiplier(self, brand: str) -> float:
        """Get multiplier based on vehicle brand"""
        brand_multipliers = self.cost_db.get('brand_cost_multipliers', {})
        brand_lower = brand.lower()

        for category, data in brand_multipliers.items():
            if not isinstance(data, dict):
                continue
            brands = data.get('brands', [])
            for b in brands:
                if b.lower() in brand_lower or brand_lower in b.lower():
                    return data.get('parts_multiplier', 1.0)
        return 1.0

    def _get_regional_multiplier(self, location: str) -> float:
        """Get multiplier based on location/city tier"""
        regional_rates = self.cost_db.get('regional_labor_rates', {})
        if location in regional_rates:
            return regional_rates[location].get('multiplier', 1.0)
        return 1.0

    def _get_workshop_multiplier(self, workshop_type: str) -> float:
        """Get multiplier based on workshop type"""
        regional_rates = self.cost_db.get('regional_labor_rates', {})
        workshop_multipliers = regional_rates.get('workshop_type_multipliers', {})
        if workshop_type in workshop_multipliers:
            return workshop_multipliers[workshop_type].get('multiplier', 1.0)
        return 1.0

    def _get_paint_type_multiplier(self, paint_type: str) -> float:
        """Get multiplier based on paint type"""
        paint_types = self.cost_db.get('paint_types', {})
        if paint_type in paint_types:
            return paint_types[paint_type].get('multiplier', 1.0)
        return 1.0

    def _get_technology_variant_multiplier(
        self,
        damage_type: str,
        variant: str
    ) -> float:
        """Get multiplier for technology variants"""
        damage_costs = self.cost_db.get('damage_costs', {})
        if damage_type in damage_costs:
            damage_data = damage_costs[damage_type]
            tech_variants = damage_data.get('technology_variants', {})
            if variant in tech_variants:
                return tech_variants[variant].get('multiplier', 1.0)
        return 1.0

    def _calculate_breakdown(
        self,
        base_costs: Dict[str, Any],
        labor_hours: float,
        labor_rate: int,
        multipliers: MultipliersApplied
    ) -> CostBreakdown:
        """Calculate detailed cost breakdown"""
        breakdown = CostBreakdown()

        breakdown.base_repair_cost = base_costs.get('repair', 0)
        breakdown.base_replace_cost = base_costs.get('replace', 0)
        breakdown.base_paint_cost = base_costs.get('paint', 0)
        breakdown.labor_cost = int(labor_hours * labor_rate)

        parts_multiplier = multipliers.get_combined_multiplier()

        breakdown.adjusted_repair_cost = int(breakdown.base_repair_cost * parts_multiplier)
        breakdown.adjusted_replace_cost = int(breakdown.base_replace_cost * parts_multiplier)
        breakdown.adjusted_paint_cost = int(breakdown.base_paint_cost * parts_multiplier)

        labor_multiplier = multipliers.regional * multipliers.workshop
        breakdown.adjusted_labor_cost = int(breakdown.labor_cost * labor_multiplier)

        breakdown.subtotal_parts = (
            breakdown.adjusted_repair_cost +
            breakdown.adjusted_replace_cost +
            breakdown.adjusted_paint_cost
        )
        breakdown.subtotal_labor = breakdown.adjusted_labor_cost
        breakdown.subtotal_before_gst = breakdown.subtotal_parts + breakdown.subtotal_labor

        gst_rate_parts = self.cost_db.get('metadata', {}).get('gst_rate_parts', 28) / 100
        gst_rate_labor = self.cost_db.get('metadata', {}).get('gst_rate_labor', 18) / 100

        breakdown.gst_on_parts = int(breakdown.subtotal_parts * gst_rate_parts)
        breakdown.gst_on_labor = int(breakdown.subtotal_labor * gst_rate_labor)
        breakdown.total_gst = breakdown.gst_on_parts + breakdown.gst_on_labor

        breakdown.total_with_gst = breakdown.subtotal_before_gst + breakdown.total_gst

        return breakdown

    def _apply_depreciation(
        self,
        breakdown: CostBreakdown,
        vehicle_age_years: float
    ) -> None:
        """Leave depreciation unapplied absent the actual policy and part data.

        The former age-only calculation applied one percentage to parts,
        labour, paint, and GST alike. Coverage wording, part material, OEM
        status, endorsements, and taxes can change the deductible basis.
        Vehicle age alone is not enough to calculate settlement.
        """
        breakdown.depreciation_percent = 0
        breakdown.depreciation_amount = 0
        breakdown.claim_settlement_estimate = breakdown.total_with_gst

    def _add_notes_and_warnings(
        self,
        estimate: CostEstimate,
        vehicle_info: VehicleInfo,
        base_costs: Dict[str, Any]
    ) -> None:
        """Add helpful notes and warnings"""
        if estimate.multipliers.vehicle_segment > 1.5:
            estimate.notes.append(
                f"Luxury/premium vehicle segment increases costs by {(estimate.multipliers.vehicle_segment - 1) * 100:.0f}%"
            )

        if estimate.multipliers.brand > 2.0:
            estimate.notes.append(
                f"Premium brand parts cost {estimate.multipliers.brand:.1f}x standard parts"
            )

        if estimate.multipliers.regional > 1.2:
            estimate.notes.append(
                f"Metro city labor rates are {(estimate.multipliers.regional - 1) * 100:.0f}% higher"
            )

        if estimate.breakdown.depreciation_percent > 0:
            estimate.notes.append(
                f"IRDA depreciation of {estimate.breakdown.depreciation_percent}% applied based on vehicle age"
            )

        if estimate.breakdown.total_with_gst > 50000:
            estimate.warnings.append(
                "High repair cost - consider total loss assessment if vehicle value is low"
            )

        estimate.warnings.append(
            "Indicative price table has no per-item source citation; verify current vehicle-specific workshop/OEM pricing."
        )
        estimate.warnings.append(
            "No policy wording or part-material basis was provided; depreciation and settlement eligibility were not calculated."
        )

        part = base_costs.get('part', '')
        if 'glass' in part or 'windscreen' in estimate.damage_type.lower():
            estimate.notes.append("Glass parts have 0% depreciation as per IRDA guidelines")

        if 'headlight' in estimate.damage_type.lower() or 'taillight' in estimate.damage_type.lower():
            estimate.notes.append("Light assembly costs vary significantly based on technology (Halogen/LED/Matrix)")

    def get_supported_damage_types(self) -> List[str]:
        """Get list of all supported damage types"""
        return list(self.cost_db.get('damage_costs', {}).keys())

    def get_vehicle_segments(self) -> Dict[str, Any]:
        """Get all vehicle segments with details"""
        return self.cost_db.get('vehicle_segments', {})

    def get_brand_categories(self) -> Dict[str, Any]:
        """Get all brand categories with multipliers"""
        return self.cost_db.get('brand_cost_multipliers', {})

    def get_database_metadata(self) -> Dict[str, Any]:
        """Get cost database metadata"""
        return self.cost_db.get('metadata', {})


# ============================================================================
# Production-Grade v3 Cost Estimator Constants
# ============================================================================

# Realistic base costs for Indian market (2026, in INR)
# Based on average repair shop costs for mid-segment cars (Kia Seltos / Hyundai Creta tier)
DAMAGE_BASE_COSTS = {
    "dent":         8000,   # Small dent repair
    "scratch":      5000,   # Paint scratch repair
    "crack":       12000,   # Crack repair (structural)
    "shatter":     22000,   # Shatter / broken part replacement
    "glass shatter": 22000,
    "deformation": 25000,   # Panel deformation (structural — most expensive)
    "paint_damage": 4000,   # Paint damage only
    "glass_damage": 18000,  # Glass damage (windshield / rear window)
    "lamp broken":  12000,  # Headlight/taillight replacement
    "tire flat":    6000,   # Tire replacement
}

# Vehicle type multipliers keyed by uppercase strings
VEHICLE_MULTIPLIERS = {
    "CAR":          1.0,   # Reference baseline
    "MOTORCYCLE":   0.55,  # Cheaper parts, simpler structure
    "AUTO_RICKSHAW": 0.60, # Three-wheeler, budget repairs
    "BIKE":         0.40,  # Bicycles
    "BUS":          2.20,  # Commercial vehicle, expensive parts
    "TRUCK":        1.90,  # Heavy vehicle
    "VAN":          1.20,  # Slightly larger than car
    "SEDAN":        1.00,
    "SUV":          1.30,  # Larger panels, premium parts
    "HATCHBACK":    0.95,
    "MINIVAN":      1.20,
    "PICKUP":       1.30,
    "PLANE":        5.00,
    "SHIP":         5.00,
    "TRAIN":        5.00,
}

# Part location multipliers
PART_LOCATION_MULTIPLIERS = {
    "front_bumper":          1.00,
    "grille":                0.70,
    "hood":                  1.30,  # Engine-bay access premium
    "windshield":            1.50,  # OEM glass + ADAS recalibration
    "front_left_headlight":  1.00,
    "front_right_headlight": 1.00,
    "front_left_fender":     1.10,
    "front_right_fender":    1.10,
    "front_left_door":       1.10,
    "front_right_door":      1.10,
    "left_side_mirror":      0.80,
    "right_side_mirror":     0.80,
    "rear_bumper":           1.05,  # Sensors / parking assist
    "trunk":                 1.20,  # Boot lid alignment + gas struts
    "rear_window":           1.40,  # Heated + demister elements
    "rear_left_taillight":   0.90,
    "rear_right_taillight":  0.90,
    "rear_left_fender":      1.15,  # Quarter panel (structural)
    "rear_right_fender":     1.15,
    "rear_left_door":        1.10,
    "rear_right_door":       1.10,
    "roof":                  1.20,
    "front_left_wheel":      0.90,
    "front_right_wheel":     0.90,
    "rear_left_wheel":       0.90,
    "rear_right_wheel":      0.90,
    "vehicle_body":          1.10,
    "unknown":               1.00,
}

# Labor cost multipliers (as percentage of parts cost)
LABOR_MULTIPLIERS = {
    "dent": 0.60,
    "scratch": 0.50,
    "crack": 0.70,
    "shatter": 0.40,
    "glass shatter": 0.40,
    "deformation": 0.80,
    "paint_damage": 0.50,
    "glass_damage": 0.40,
    "lamp broken": 0.30,
    "tire flat": 0.20,
}

def get_size_multiplier(area_pct: float) -> float:
    """Calculate size multiplier based on damage area percentage"""
    if area_pct < 1.0:
        return 0.6
    elif area_pct < 5.0:
        return 0.85
    elif area_pct < 15.0:
        return 1.0
    elif area_pct < 30.0:
        return 1.4
    else:
        return 1.8

def get_confidence_multiplier(confidence: float) -> float:
    """Reduce cost for low confidence detections"""
    if confidence < 0.50:
        return 0.6
    elif confidence < 0.70:
        return 0.8
    elif confidence < 0.85:
        return 0.95
    else:
        return 1.0


# ============================================================================
# Legacy V3 compatibility interface (Subclass of EnhancedCostEstimator)
# ============================================================================

class CostEstimatorV3(EnhancedCostEstimator):
    """Compatibility interface that fails closed until price data is validated."""

    def __init__(self, cost_db_path: Optional[str] = None):
        super().__init__(cost_db_path=cost_db_path)
        logger.info("Cost Estimator V3 initialized in fail-closed mode")

    def estimate(
        self,
        vehicle_type: str,
        damages: List[Dict],
        vehicle_confidence: float = 1.0,
    ) -> Dict[str, Any]:
        """Return no-damage status or evidence-only rows, never generic prices."""
        _ = vehicle_confidence
        if not damages:
            return {
                "total_cost": 0.0,
                "parts_cost": 0.0,
                "labor_cost": 0.0,
                "vehicle_type": vehicle_type,
                "damage_count": 0,
                "cost_breakdown": [],
                "currency": "INR",
                "notes": ["No damage findings were supplied; this is not a repair-price estimate."],
                "estimate_status": "no_damages",
                "pricing_source_status": "not_applicable_no_damages",
                "claim_settlement_ready": False,
            }

        cost_breakdown = [{
            "damage_type": str(damage.get("damage_type", "unknown")),
            "part": str(damage.get("part", "unknown")),
            "status": "unpriced_requires_current_source_quote",
            "total_cost": None,
            "confidence": damage.get("confidence"),
            "area_percentage": damage.get("area_percentage"),
        } for damage in damages]
        return {
            "total_cost": None,
            "parts_cost": None,
            "labor_cost": None,
            "vehicle_type": vehicle_type,
            "damage_count": len(damages),
            "priced_damage_count": 0,
            "unpriced_damage_count": len(damages),
            "cost_breakdown": cost_breakdown,
            "currency": "INR",
            "estimate_status": "unavailable",
            "pricing_source_status": "no_verified_vehicle_specific_quote_or_invoice_benchmark",
            "claim_settlement_ready": False,
            "notes": [
                "No monetary repair-price estimate was produced.",
                "Model damage labels, severity, confidence, and image area do not establish repair scope or current price.",
                "Obtain an exact-variant workshop/OEM quote and surveyor-confirmed line items.",
            ],
        }

    def estimate_with_severity(
        self,
        vehicle_type: str,
        damages: List[Dict],
        severity: Dict,
        vehicle_confidence: float = 1.0,
        internal_damage_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base_estimate = self.estimate(vehicle_type, damages, vehicle_confidence)

        severity_level = severity.get("severity_level", "moderate")
        severity_score = severity.get("severity_score", 0.5)
        # Severity and M5's internal-component score are not independently
        # validated as monetary loss models. Do not turn either into an
        # arbitrary claim-cost multiplier. They remain review metadata only.
        estimate_status = base_estimate.get("estimate_status", "unavailable")
        base_total = base_estimate.get("total_cost") if estimate_status != "unavailable" else None
        risk_index = (
            internal_damage_data.get("vehicle_level_internal_damage_risk")
            if internal_damage_data else None
        )
        notes = list(base_estimate.get("notes", []))
        if internal_damage_data:
            notes.append(
                "M5 internal-damage output is an uncalibrated review-priority index; "
                "it does not add monetary cost. Obtain physical inspection and a priced estimate."
            )
        notes.append(
            "No severity multiplier was applied; repair scope and pricing require surveyor/workshop confirmation."
        )

        return {
            **base_estimate,
            "base_total": base_total,
            "severity_markup": 0.0,
            "severity_markup_percent": 0.0,
            "internal_damage_markup": 0.0,
            "internal_damage_markup_percent": 0.0,
            "adjusted_total": base_total,
            "severity_level": severity_level,
            "severity_score": severity_score,
            "internal_damage_risk_index": risk_index,
            "internal_damage_risk_semantics": (
                "uncalibrated_heuristic_priority_index_not_probability"
                if risk_index is not None else "unavailable"
            ),
            "estimate_status": estimate_status,
            "claim_settlement_ready": False,
            "notes": notes,
        }


# Convenience function for quick cost estimation
def estimate_cost(vehicle_type: str, damages: List[Dict]) -> Dict[str, Any]:
    """Convenience function for quick cost estimation."""
    estimator = CostEstimatorV3()
    return estimator.estimate(vehicle_type, damages)


# Convenience function to create VehicleInfo from dict
def create_vehicle_info_from_dict(data: Dict[str, Any]) -> VehicleInfo:
    """Create VehicleInfo from dictionary"""
    return VehicleInfo(
        brand=data.get('brand', 'Unknown'),
        model=data.get('model'),
        segment=data.get('segment', 'hatchback'),
        age_years=data.get('age_years', 0.0),
        paint_type=data.get('paint_type', 'standard_solid'),
        ex_showroom_price=data.get('ex_showroom_price'),
        vehicle_type=data.get('vehicle_type', 'car')
    )


# Singleton pattern instances
_v3_estimator_instance: Optional[CostEstimatorV3] = None

def get_cost_estimator() -> CostEstimatorV3:
    """Get singleton instance of cost estimator"""
    global _v3_estimator_instance
    if _v3_estimator_instance is None:
        _v3_estimator_instance = CostEstimatorV3()
    return _v3_estimator_instance
