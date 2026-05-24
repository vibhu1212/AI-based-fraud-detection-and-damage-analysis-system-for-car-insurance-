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
import logging
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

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

# Vehicle type multipliers keyed by the INTERNAL TYPE CODES produced
# by VehicleClassifier (uppercase strings). All keys from
# VEHICLE_TYPE_MAPPING must have entries here.
VEHICLE_MULTIPLIERS = {
    # Core road vehicles (most common insurance cases)
    "CAR":          1.0,   # Reference baseline
    "MOTORCYCLE":   0.55,  # Cheaper parts, simpler structure
    "AUTO_RICKSHAW": 0.60, # Three-wheeler, budget repairs
    "BIKE":         0.40,  # Bicycles
    "BUS":          2.20,  # Commercial vehicle, expensive parts
    "TRUCK":        1.90,  # Heavy vehicle
    "VAN":          1.20,  # Slightly larger than car
    # Specific car sub-types (if classifier ever emits these)
    "SEDAN":        1.00,
    "SUV":          1.30,  # Larger panels, premium parts
    "HATCHBACK":    0.95,
    "MINIVAN":      1.20,
    "PICKUP":       1.30,
    # Rare / non-insurable types
    "PLANE":        5.00,
    "SHIP":         5.00,
    "TRAIN":        5.00,
}

# Part location multipliers keyed on the CANONICAL names produced by M3/M4.
# Bug fix: previous version used 'back_*' aliases that never matched M4 output
# (which uses 'rear_*'), so every rear claim silently fell back to 1.0.
PART_LOCATION_MULTIPLIERS = {
    # --- Front ---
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
    # --- Rear ---
    "rear_bumper":           1.05,  # Sensors / parking assist
    "trunk":                 1.20,  # Boot lid alignment + gas struts
    "rear_window":           1.40,  # Heated + demister elements
    "rear_left_taillight":   0.90,
    "rear_right_taillight":  0.90,
    "rear_left_fender":      1.15,  # Quarter panel (structural)
    "rear_right_fender":     1.15,
    "rear_left_door":        1.10,
    "rear_right_door":       1.10,
    # --- Top ---
    "roof":                  1.20,
    # --- Wheels ---
    "front_left_wheel":      0.90,
    "front_right_wheel":     0.90,
    "rear_left_wheel":       0.90,
    "rear_right_wheel":      0.90,
    # --- Structural ---
    "vehicle_body":          1.10,
    "unknown":               1.00,
}

# Labor cost multipliers (as percentage of parts cost)
LABOR_MULTIPLIERS = {
    "dent": 0.60,  # 60% labor (dent removal is labor-intensive)
    "scratch": 0.50,  # 50% labor (painting)
    "crack": 0.70,  # 70% labor (structural repair)
    "shatter": 0.40,  # 40% labor (replacement is simpler)
    "glass shatter": 0.40,
    "deformation": 0.80,  # 80% labor (panel beating)
    "paint_damage": 0.50,
    "glass_damage": 0.40,
    "lamp broken": 0.30,  # 30% labor (simple replacement)
    "tire flat": 0.20,  # 20% labor (quick replacement)
}

def get_size_multiplier(area_pct: float) -> float:
    """
    Calculate size multiplier based on damage area percentage.

    Calibrated for real smartphone photos where a dent on a door panel
    typically occupies 1-8% of the image when photographed at normal
    distance. Very small boxes (<1%) are usually noise; large boxes (>15%)
    indicate severe panel damage or close-up shots.

    Tiers:
        < 1.0% : 0.6x (likely noise / micro-scratch)
        1-5%   : 0.85x (small dent / chip)
        5-15%  : 1.0x (normal damage area) [reference]
        15-30% : 1.4x (large panel damage)
        > 30%  : 1.8x (catastrophic / close-up severe damage)
    """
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


# Confidence multipliers (reduce cost for uncertain detections)
def get_confidence_multiplier(confidence: float) -> float:
    """
    Reduce cost for low confidence detections.
    <50%: 0.6x
    50-70%: 0.8x
    70-85%: 0.95x
    >85%: 1.0x
    """
    if confidence < 0.50:
        return 0.6
    elif confidence < 0.70:
        return 0.8
    elif confidence < 0.85:
        return 0.95
    else:
        return 1.0


class CostEstimatorV3:
    """
    Production-grade cost estimation with realistic pricing and multiple factors.
    """

    def __init__(self):
        logger.info("Cost Estimator V3 initialized (production-grade)")

    def estimate(
        self,
        vehicle_type: str,
        damages: List[Dict],
        vehicle_confidence: float = 1.0
    ) -> Dict[str, Any]:
        """
        Estimate repair cost based on vehicle type and detected damages.

        Args:
            vehicle_type: Type of vehicle (Car, Bus, Truck, etc.)
            damages: List of damage detections from M4
            vehicle_confidence: Confidence of vehicle classification

        Returns:
            Dict with cost breakdown and total estimate
        """
        if not damages:
            return {
                "total_cost": 0.0,
                "parts_cost": 0.0,
                "labor_cost": 0.0,
                "vehicle_type": vehicle_type,
                "vehicle_multiplier": 1.0,
                "damage_count": 0,
                "cost_breakdown": [],
                "confidence_level": "high",
                "avg_damage_confidence": 0.0,
                "currency": "INR",
                "notes": [
                    "No damages detected",
                ],
            }

        # Get vehicle multiplier — normalise key to UPPERCASE to match
        # classifier output codes and fall back to 1.0 for unknown types.
        vehicle_mult = VEHICLE_MULTIPLIERS.get(
            vehicle_type.upper(),
            VEHICLE_MULTIPLIERS.get(vehicle_type, 1.0)
        )

        # Calculate cost for each damage
        cost_breakdown = []
        total_parts_cost = 0.0
        total_labor_cost = 0.0

        for damage in damages:
            damage_type = damage.get("damage_type", "dent")
            confidence = damage.get("confidence", 0.5)
            area_pct = damage.get("area_percentage", 5.0)
            part = damage.get("part", "unknown")

            # Base cost
            base_cost = DAMAGE_BASE_COSTS.get(damage_type, 8000)

            # Apply multipliers
            size_mult = get_size_multiplier(area_pct)
            conf_mult = get_confidence_multiplier(confidence)
            part_mult = PART_LOCATION_MULTIPLIERS.get(part, 1.0)

            # Calculate parts cost
            parts_cost = base_cost * vehicle_mult * size_mult * conf_mult * part_mult

            # Calculate labor cost
            labor_mult = LABOR_MULTIPLIERS.get(damage_type, 0.50)
            labor_cost = parts_cost * labor_mult

            # Total for this damage
            damage_total = parts_cost + labor_cost

            cost_breakdown.append({
                "damage_type": damage_type,
                "part": part,
                "confidence": confidence,
                "area_percentage": area_pct,
                "base_cost": base_cost,
                "parts_cost": round(parts_cost, 2),
                "labor_cost": round(labor_cost, 2),
                "total_cost": round(damage_total, 2),
                "multipliers": {
                    "vehicle": vehicle_mult,
                    "size": size_mult,
                    "confidence": conf_mult,
                    "part_location": part_mult,
                    "labor": labor_mult,
                },
            })

            total_parts_cost += parts_cost
            total_labor_cost += labor_cost

        # Total cost
        total_cost = total_parts_cost + total_labor_cost

        # Confidence level assessment
        avg_confidence = sum(d.get("confidence", 0.5) for d in damages) / len(damages)
        if avg_confidence > 0.75:
            confidence_level = "high"
        elif avg_confidence > 0.50:
            confidence_level = "medium"
        else:
            confidence_level = "low"

        return {
            "total_cost": round(total_cost, 2),
            "parts_cost": round(total_parts_cost, 2),
            "labor_cost": round(total_labor_cost, 2),
            "vehicle_type": vehicle_type,
            "vehicle_multiplier": vehicle_mult,
            "damage_count": len(damages),
            "cost_breakdown": cost_breakdown,
            "confidence_level": confidence_level,
            "avg_damage_confidence": round(avg_confidence, 4),
            "currency": "INR",
            "notes": [
                "Costs are estimates based on average Indian market rates (2026)",
                "Actual costs may vary by location and repair shop",
                "Labor costs included (typically 20-80% of parts cost)",
                "Low confidence detections have reduced cost estimates",
            ],
        }

    def estimate_with_severity(
        self,
        vehicle_type: str,
        damages: List[Dict],
        severity: Dict,
        vehicle_confidence: float = 1.0
    ) -> Dict[str, Any]:
        """
        Estimate cost with severity-based adjustments.
        """
        base_estimate = self.estimate(vehicle_type, damages, vehicle_confidence)

        # Add severity-based markup
        severity_level = severity.get("severity_level", "moderate")
        severity_score = severity.get("severity_score", 0.5)

        # Severity markup (for hidden damages and complexity)
        severity_markups = {
            "minor": 1.05,  # 5% markup
            "moderate": 1.15,  # 15% markup
            "severe": 1.30,  # 30% markup
            "totalled": 1.50,  # 50% markup
        }

        markup = severity_markups.get(severity_level, 1.15)

        # Apply markup
        adjusted_total = base_estimate["total_cost"] * markup
        markup_amount = adjusted_total - base_estimate["total_cost"]

        return {
            **base_estimate,
            "base_total": base_estimate["total_cost"],
            "severity_markup": round(markup_amount, 2),
            "severity_markup_percent": round((markup - 1.0) * 100, 1),
            "adjusted_total": round(adjusted_total, 2),
            "severity_level": severity_level,
            "severity_score": severity_score,
            "notes": base_estimate["notes"] + [
                f"Severity markup applied: {round((markup - 1.0) * 100, 1)}% for {severity_level} damage",
                "Markup accounts for hidden damages and repair complexity",
            ],
        }


# Convenience function for backward compatibility
def estimate_cost(vehicle_type: str, damages: List[Dict]) -> Dict[str, Any]:
    """Convenience function for quick cost estimation."""
    estimator = CostEstimatorV3()
    return estimator.estimate(vehicle_type, damages)


# Backward compatibility aliases
EnhancedCostEstimator = CostEstimatorV3  # Alias for v2 compatibility
VehicleInfo = Dict[str, Any]  # Type alias for vehicle information

def get_cost_estimator():
    """Factory function to get cost estimator instance (v2 compatibility)"""
    return CostEstimatorV3()
