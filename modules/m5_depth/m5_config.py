"""
M5 — 3D Damage Depth Estimation: single canonical configuration.

This is the ONLY configuration module for M5. It replaces the previous split
between modules/m5_depth/m5_config.py (a partial config) and
modules/m5_depth_estimation/backend/m5_config.py (the 1,073-line knowledge base
that the live module secretly depended on through a symlink). Both now live
here, so no import can cross a module tree.

Contents
--------
  REPO_ROOT / BACKEND_ROOT / *_DIR   path resolution that does not depend on
                                     being imported through a symlink
  PART_KNOWLEDGE                     per-part internal components, sensor
                                     locations and vulnerability priors
  DAMAGE_TYPE_SEVERITY               priors per damage class
  RISK_THRESHOLDS                    LOW / MODERATE / HIGH / CRITICAL cut-offs
  DEPTH_SCORING_WEIGHTS              weights of the internal-damage model
  MonoDepthConfig / GaussianSplatConfig / VolumeConfig
                                     retained for the legacy multi-view path
  M5MeasurementConfig / M5UncertaintyConfig / M5Grade / M5DepthSource /
  M5PerformanceBudget                measurement, uncertainty, grading and
                                     performance constants (plan section 8)
"""
from pathlib import Path
from typing import Dict, List, Any


# Pinned to the locally evaluated Hugging Face snapshot. Updating this revision
# requires a new model review, license check, and regression benchmark.
DEPTHPRO_MODEL_ID = "apple/DepthPro-hf"
DEPTHPRO_MODEL_REVISION = "de816c8ce7168afcb231f96d501d72b869d0beda"


# ------------------------------------------------------------------ paths --
def _find_repo_root() -> Path:
    """Walk upward until the repository root is found.

    ``__file__`` may be a symlinked path (backend/app/services/...) or the real
    one (modules/m5_depth/...). Resolving symlinks first means the search always
    starts from the real file, and the marker test - a directory that contains
    both ``backend/`` and ``modules/`` - identifies the root either way.
    """
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "backend" / "app").is_dir() and (candidate / "modules").is_dir():
            return candidate
    return here.parents[2]          # historical behaviour (imported via app/services)


REPO_ROOT = _find_repo_root()
BACKEND_ROOT = REPO_ROOT / "backend"
MODELS_DIR = BACKEND_ROOT / "models"
STORAGE_DIR = BACKEND_ROOT / "storage"
M5_OUTPUT_DIR = STORAGE_DIR / "m5_outputs"
POINTCLOUD_DIR = M5_OUTPUT_DIR / "pointclouds"
DEPTHMAP_DIR = M5_OUTPUT_DIR / "depthmaps"
SPLAT_WORK_DIR = M5_OUTPUT_DIR / "splat_workspace"

for _d in (M5_OUTPUT_DIR, POINTCLOUD_DIR, DEPTHMAP_DIR, SPLAT_WORK_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:                    # read-only deploy: directories are best-effort
        pass


# ----------------------------------------------------------- knowledge base --
PART_KNOWLEDGE: Dict[str, Dict[str, Any]] = {
    "front_bumper": {
        "internal_components": [
            "Bumper Reinforcement Beam",
            "Crash Absorber",
            "Mounting Brackets",
            "Parking Sensors",
            "Radar Sensor",
            "Wiring Harness",
            "Grille Support",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_impact",
            "near_mounting_points",
            "sensor_proximity",
        ],
        "typical_internal_depth_mm": 40,
        "structural_depth_threshold_mm": 15,
        "sensor_locations": [
            {"name": "parking_sensor", "offset_x_pct": 0.25, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.50, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.75, "offset_y_pct": 0.5},
            {"name": "radar", "offset_x_pct": 0.50, "offset_y_pct": 0.3},
        ],
        "sensitivity_to_depth": 0.8,
        "base_risk_multiplier": 1.0,
    },
    "rear_bumper": {
        "internal_components": [
            "Reinforcement Beam",
            "Crash Absorber",
            "Parking Sensors",
            "Mounting Hardware",
            "Wiring Harness",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "near_mounting_points",
            "sensor_proximity",
        ],
        "typical_internal_depth_mm": 35,
        "structural_depth_threshold_mm": 12,
        "sensor_locations": [
            {"name": "parking_sensor", "offset_x_pct": 0.25, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.50, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.75, "offset_y_pct": 0.5},
        ],
        "sensitivity_to_depth": 0.75,
        "base_risk_multiplier": 0.95,
    },
    "front_left_fender": {
        "internal_components": [
            "Mounting Brackets",
            "Wheel Well Liner",
            "Nearby Suspension Components",
            "Wiring Channels",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "proximity_to_wheel_well",
            "near_suspension",
        ],
        "typical_internal_depth_mm": 25,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.6,
        "base_risk_multiplier": 0.7,
    },
    "rear_left_fender": {
        "internal_components": [
            "Mounting Brackets",
            "Wheel Well Liner",
            "Fuel Filler Neck (if applicable)",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "proximity_to_wheel_well",
        ],
        "typical_internal_depth_mm": 25,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.6,
        "base_risk_multiplier": 0.65,
    },
    "front_left_door": {
        "internal_components": [
            "Door Impact Beam",
            "Window Regulator",
            "Door Lock Mechanism",
            "Side Airbag Module",
            "Wiring Harness",
            "Speaker",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_door_impact",
            "near_airbag_zone",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 12,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 0.85,
    },
    "front_right_door": {
        "internal_components": [
            "Door Impact Beam",
            "Window Regulator",
            "Door Lock Mechanism",
            "Side Airbag Module",
            "Wiring Harness",
            "Speaker",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_door_impact",
            "near_airbag_zone",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 12,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 0.85,
    },
    "rear_left_door": {
        "internal_components": [
            "Door Impact Beam",
            "Window Regulator",
            "Door Lock Mechanism",
            "Wiring Harness",
            "Speaker",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_door_impact",
        ],
        "typical_internal_depth_mm": 28,
        "structural_depth_threshold_mm": 11,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.65,
        "base_risk_multiplier": 0.8,
    },
    "rear_right_door": {
        "internal_components": [
            "Door Impact Beam",
            "Window Regulator",
            "Door Lock Mechanism",
            "Wiring Harness",
            "Speaker",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_door_impact",
        ],
        "typical_internal_depth_mm": 28,
        "structural_depth_threshold_mm": 11,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.65,
        "base_risk_multiplier": 0.8,
    },
    "hood": {
        "internal_components": [
            "Hood Latch Mechanism",
            "Hood Insulation Pad",
            "Engine Components (if penetration)",
            "Bonnet Release Cable",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "near_latch_region",
            "central_buckling",
            "proximity_to_engine",
        ],
        "typical_internal_depth_mm": 35,
        "structural_depth_threshold_mm": 15,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 0.9,
    },
    "trunk": {
        "internal_components": [
            "Trunk Latch Mechanism",
            "Spare Tire Well",
            "Rear Impact Structure",
            "Wiring Harness",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "near_latch_region",
            "central_buckling",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 12,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.65,
        "base_risk_multiplier": 0.75,
    },
    "windshield": {
        "internal_components": [
            "Camera Module (ADAS)",
            "Rain Sensor",
            "Antenna",
            "Mirror Mount",
        ],
        "risk_factors": [
            "crack_propagation",
            "spider_web_pattern",
            "impact_point_depth",
            "near_camera_zone",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [
            {"name": "camera", "offset_x_pct": 0.50, "offset_y_pct": 0.15},
            {"name": "rain_sensor", "offset_x_pct": 0.50, "offset_y_pct": 0.30},
            {"name": "mirror_mount", "offset_x_pct": 0.50, "offset_y_pct": 0.45},
        ],
        "sensitivity_to_depth": 0.3,
        "base_risk_multiplier": 1.1,
    },
    "rear_window": {
        "internal_components": [
            "Defogger Wiring",
            "Antenna",
            "Wiper Motor (if equipped)",
        ],
        "risk_factors": [
            "crack_propagation",
            "impact_point_depth",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [
            {"name": "defogger", "offset_x_pct": 0.50, "offset_y_pct": 0.60},
        ],
        "sensitivity_to_depth": 0.25,
        "base_risk_multiplier": 0.9,
    },
    "front_left_headlight": {
        "internal_components": [
            "Headlight Housing",
            "LED/Bulb Assembly",
            "Leveling Motor",
            "Wiring Connector",
            "Mounting Tabs",
        ],
        "risk_factors": [
            "housing_crack",
            "mounting_tab_break",
            "lens_shatter",
        ],
        "typical_internal_depth_mm": 15,
        "structural_depth_threshold_mm": 5,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.5,
        "base_risk_multiplier": 1.2,
    },
    "front_right_headlight": {
        "internal_components": [
            "Headlight Housing",
            "LED/Bulb Assembly",
            "Leveling Motor",
            "Wiring Connector",
            "Mounting Tabs",
        ],
        "risk_factors": [
            "housing_crack",
            "mounting_tab_break",
            "lens_shatter",
        ],
        "typical_internal_depth_mm": 15,
        "structural_depth_threshold_mm": 5,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.5,
        "base_risk_multiplier": 1.2,
    },
    "rear_left_taillight": {
        "internal_components": [
            "Taillight Housing",
            "LED/Bulb Assembly",
            "Wiring Connector",
            "Mounting Tabs",
        ],
        "risk_factors": [
            "housing_crack",
            "mounting_tab_break",
            "lens_shatter",
        ],
        "typical_internal_depth_mm": 12,
        "structural_depth_threshold_mm": 4,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.45,
        "base_risk_multiplier": 1.1,
    },
    "rear_right_taillight": {
        "internal_components": [
            "Taillight Housing",
            "LED/Bulb Assembly",
            "Wiring Connector",
            "Mounting Tabs",
        ],
        "risk_factors": [
            "housing_crack",
            "mounting_tab_break",
            "lens_shatter",
        ],
        "typical_internal_depth_mm": 12,
        "structural_depth_threshold_mm": 4,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.45,
        "base_risk_multiplier": 1.1,
    },
    "grille": {
        "internal_components": [
            "Radiator",
            "AC Condenser",
            "Cooling Fan",
            "Hood Latch Support",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "near_radiator",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 1.0,
    },
    "roof": {
        "internal_components": [
            "Roof Rail Mounts",
            "Antenna",
            "Sunroof Mechanism (if equipped)",
            "Headliner",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "near_sunroof",
        ],
        "typical_internal_depth_mm": 20,
        "structural_depth_threshold_mm": 8,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.5,
        "base_risk_multiplier": 0.8,
    },
    "front_bumper_cover": {
        "internal_components": [
            "Bumper Reinforcement Beam",
            "Crash Absorber",
            "Mounting Brackets",
            "Parking Sensors",
            "Radar Sensor",
            "Wiring Harness",
            "Grille Support",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_impact",
            "near_mounting_points",
            "sensor_proximity",
        ],
        "typical_internal_depth_mm": 40,
        "structural_depth_threshold_mm": 15,
        "sensor_locations": [
            {"name": "parking_sensor", "offset_x_pct": 0.25, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.50, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.75, "offset_y_pct": 0.5},
            {"name": "radar", "offset_x_pct": 0.50, "offset_y_pct": 0.3},
        ],
        "sensitivity_to_depth": 0.8,
        "base_risk_multiplier": 1.0,
    },
    "rear_bumper_cover": {
        "internal_components": [
            "Reinforcement Beam",
            "Crash Absorber",
            "Parking Sensors",
            "Mounting Hardware",
            "Wiring Harness",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "near_mounting_points",
            "sensor_proximity",
        ],
        "typical_internal_depth_mm": 35,
        "structural_depth_threshold_mm": 12,
        "sensor_locations": [
            {"name": "parking_sensor", "offset_x_pct": 0.25, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.50, "offset_y_pct": 0.5},
            {"name": "parking_sensor", "offset_x_pct": 0.75, "offset_y_pct": 0.5},
        ],
        "sensitivity_to_depth": 0.75,
        "base_risk_multiplier": 0.95,
    },
    "front_door": {
        "internal_components": [
            "Door Impact Beam",
            "Window Regulator",
            "Door Lock Mechanism",
            "Side Airbag Module",
            "Wiring Harness",
            "Speaker",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_door_impact",
            "near_airbag_zone",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 12,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 0.85,
    },
    "rear_door": {
        "internal_components": [
            "Door Impact Beam",
            "Window Regulator",
            "Door Lock Mechanism",
            "Wiring Harness",
            "Speaker",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "central_door_impact",
        ],
        "typical_internal_depth_mm": 28,
        "structural_depth_threshold_mm": 11,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.65,
        "base_risk_multiplier": 0.8,
    },
    "front_fender": {
        "internal_components": [
            "Mounting Brackets",
            "Wheel Well Liner",
            "Nearby Suspension Components",
            "Wiring Channels",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "proximity_to_wheel_well",
            "near_suspension",
        ],
        "typical_internal_depth_mm": 25,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.6,
        "base_risk_multiplier": 0.7,
    },
    "quarter_panel_rear_side": {
        "internal_components": [
            "Mounting Brackets",
            "Wheel Well Liner",
            "Fuel Filler Neck (if applicable)",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "proximity_to_wheel_well",
        ],
        "typical_internal_depth_mm": 25,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.6,
        "base_risk_multiplier": 0.65,
    },
    "front_grille": {
        "internal_components": [
            "Radiator",
            "AC Condenser",
            "Cooling Fan",
            "Hood Latch Support",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "near_radiator",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 1.0,
    },
    "headlight_assembly": {
        "internal_components": [
            "Headlight Housing",
            "LED/Bulb Assembly",
            "Leveling Motor",
            "Wiring Connector",
            "Mounting Tabs",
        ],
        "risk_factors": [
            "housing_crack",
            "mounting_tab_break",
            "lens_shatter",
        ],
        "typical_internal_depth_mm": 15,
        "structural_depth_threshold_mm": 5,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.5,
        "base_risk_multiplier": 1.2,
    },
    "taillight_assembly": {
        "internal_components": [
            "Taillight Housing",
            "LED/Bulb Assembly",
            "Wiring Connector",
            "Mounting Tabs",
        ],
        "risk_factors": [
            "housing_crack",
            "mounting_tab_break",
            "lens_shatter",
        ],
        "typical_internal_depth_mm": 12,
        "structural_depth_threshold_mm": 4,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.45,
        "base_risk_multiplier": 1.1,
    },
    "hood_bonnet": {
        "internal_components": [
            "Hood Latch Mechanism",
            "Hood Insulation Pad",
            "Engine Components (if penetration)",
            "Bonnet Release Cable",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "near_latch_region",
            "central_buckling",
            "proximity_to_engine",
        ],
        "typical_internal_depth_mm": 35,
        "structural_depth_threshold_mm": 15,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 0.9,
    },
    "tailgate_boot_lid": {
        "internal_components": [
            "Trunk Latch Mechanism",
            "Spare Tire Well",
            "Rear Impact Structure",
            "Wiring Harness",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "near_latch_region",
            "central_buckling",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 12,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.65,
        "base_risk_multiplier": 0.75,
    },
    "rocker_panel_running_board": {
        "internal_components": [
            "Structural Reinforcement",
            "Step Mounting Brackets",
            "Wiring Channels",
        ],
        "risk_factors": [
            "high_depth_deformation",
            "large_affected_area",
            "structural_integrity",
        ],
        "typical_internal_depth_mm": 25,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.6,
        "base_risk_multiplier": 0.7,
    },
    "side_view_mirror": {
        "internal_components": [
            "Mirror Housing",
            "Mirror Glass",
            "Adjustment Motor",
            "Wiring Connector",
            "Blind Spot Sensor (if equipped)",
        ],
        "risk_factors": [
            "housing_crack",
            "glass_break",
            "motor_damage",
        ],
        "typical_internal_depth_mm": 10,
        "structural_depth_threshold_mm": 3,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.4,
        "base_risk_multiplier": 1.0,
    },
    "windshield_glass": {
        "internal_components": [
            "Camera Module (ADAS)",
            "Rain Sensor",
            "Antenna",
            "Mirror Mount",
        ],
        "risk_factors": [
            "crack_propagation",
            "spider_web_pattern",
            "impact_point_depth",
            "near_camera_zone",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [
            {"name": "camera", "offset_x_pct": 0.50, "offset_y_pct": 0.15},
            {"name": "rain_sensor", "offset_x_pct": 0.50, "offset_y_pct": 0.30},
            {"name": "mirror_mount", "offset_x_pct": 0.50, "offset_y_pct": 0.45},
        ],
        "sensitivity_to_depth": 0.3,
        "base_risk_multiplier": 1.1,
    },
    "rear_window_glass": {
        "internal_components": [
            "Defogger Wiring",
            "Antenna",
            "Wiper Motor (if equipped)",
        ],
        "risk_factors": [
            "crack_propagation",
            "impact_point_depth",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [
            {"name": "defogger", "offset_x_pct": 0.50, "offset_y_pct": 0.60},
        ],
        "sensitivity_to_depth": 0.25,
        "base_risk_multiplier": 0.9,
    },
    "door_handle": {
        "internal_components": [
            "Handle Mechanism",
            "Latch Cable",
            "Wiring (if illuminated)",
        ],
        "risk_factors": [
            "mechanism_damage",
        ],
        "typical_internal_depth_mm": 5,
        "structural_depth_threshold_mm": 2,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.3,
        "base_risk_multiplier": 0.5,
    },
    "b_pillar": {
        "internal_components": [
            "Structural Reinforcement",
            "Seatbelt Anchor",
            "Wiring Channels",
        ],
        "risk_factors": [
            "structural_integrity",
            "seatbelt_compromise",
        ],
        "typical_internal_depth_mm": 30,
        "structural_depth_threshold_mm": 10,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.8,
        "base_risk_multiplier": 1.3,
    },
    "ac_condenser": {
        "internal_components": [
            "Condenser Core",
            "Mounting Brackets",
            "Refrigerant Lines",
        ],
        "risk_factors": [
            "refrigerant_leak",
            "core_damage",
        ],
        "typical_internal_depth_mm": 25,
        "structural_depth_threshold_mm": 8,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 1.0,
    },
    "alloy_wheel": {
        "internal_components": [
            "Wheel Rim",
            "Tire",
            "Wheel Bearings",
            "Brake Components (proximity)",
        ],
        "risk_factors": [
            "rim_crack",
            "bearing_damage",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 0.6,
    },
    "cv_axle_joint": {
        "internal_components": [
            "CV Joint",
            "Axle Shaft",
            "Boot",
        ],
        "risk_factors": [
            "boot_tear",
            "joint_damage",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 0.8,
    },
    "catalytic_converter": {
        "internal_components": [
            "Catalyst Core",
            "Heat Shield",
            "O2 Sensors",
        ],
        "risk_factors": [
            "catalyst_damage",
            "sensor_damage",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 1.5,
    },
    "cooling_fan_assembly": {
        "internal_components": [
            "Fan Motor",
            "Fan Blade",
            "Shroud",
            "Wiring",
        ],
        "risk_factors": [
            "blade_damage",
            "motor_damage",
        ],
        "typical_internal_depth_mm": 20,
        "structural_depth_threshold_mm": 5,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.5,
        "base_risk_multiplier": 1.0,
    },
    "dashboard_airbag": {
        "internal_components": [
            "Airbag Module",
            "Inflator",
            "Cover",
            "Sensors",
        ],
        "risk_factors": [
            "deployment_risk",
            "sensor_damage",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.1,
        "base_risk_multiplier": 2.0,
    },
    "engine_mounts": {
        "internal_components": [
            "Mount Bracket",
            "Rubber Isolator",
            "Bolts",
        ],
        "risk_factors": [
            "mount_failure",
            "engine_movement",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 1.2,
    },
    "exhaust_muffler": {
        "internal_components": [
            "Muffler Body",
            "Internal Baffles",
            "Mounting Hangers",
        ],
        "risk_factors": [
            "exhaust_leak",
            "hanger_failure",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 0.8,
    },
    "front_control_arm": {
        "internal_components": [
            "Control Arm",
            "Ball Joint",
            "Bushings",
        ],
        "risk_factors": [
            "ball_joint_damage",
            "bushing_failure",
            "alignment_shift",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 1.3,
    },
    "oil_pan_sump": {
        "internal_components": [
            "Oil Pan",
            "Drain Plug",
            "Oil Pickup",
            "Gasket",
        ],
        "risk_factors": [
            "oil_leak",
            "pickup_damage",
            "engine_starvation",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 1.5,
    },
    "radiator": {
        "internal_components": [
            "Radiator Core",
            "Tanks",
            "Mounting Brackets",
            "Coolant Hoses",
        ],
        "risk_factors": [
            "coolant_leak",
            "core_damage",
        ],
        "typical_internal_depth_mm": 25,
        "structural_depth_threshold_mm": 8,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.7,
        "base_risk_multiplier": 1.2,
    },
    "radiator_fan": {
        "internal_components": [
            "Fan Motor",
            "Fan Blade",
            "Shroud",
            "Wiring",
        ],
        "risk_factors": [
            "blade_damage",
            "motor_damage",
        ],
        "typical_internal_depth_mm": 20,
        "structural_depth_threshold_mm": 5,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.5,
        "base_risk_multiplier": 1.0,
    },
    "shock_absorber_strut": {
        "internal_components": [
            "Strut Assembly",
            "Spring",
            "Mount",
            "Bearing",
        ],
        "risk_factors": [
            "fluid_leak",
            "spring_break",
            "mount_failure",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.2,
        "base_risk_multiplier": 1.2,
    },
    "steering_wheel_airbag": {
        "internal_components": [
            "Airbag Module",
            "Inflator",
            "Clock Spring",
            "Cover",
        ],
        "risk_factors": [
            "deployment_risk",
            "clock_spring_damage",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.1,
        "base_risk_multiplier": 2.0,
    },
    "window_glass_side": {
        "internal_components": [
            "Window Glass",
            "Regulator",
            "Seals",
        ],
        "risk_factors": [
            "shatter",
            "regulator_damage",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.25,
        "base_risk_multiplier": 0.8,
    },
    "ultrasonic_parking_sensors": {
        "internal_components": [
            "Sensor Unit",
            "Wiring",
            "Control Module",
        ],
        "risk_factors": [
            "sensor_damage",
            "wiring_damage",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.1,
        "base_risk_multiplier": 1.5,
    },
    "weather_stripping": {
        "internal_components": [
            "Seal",
            "Retainer Clips",
        ],
        "risk_factors": [
            "water_leak",
            "wind_noise",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.1,
        "base_risk_multiplier": 0.3,
    },
    "plug_in_hybrid_electric_vehicle": {
        "internal_components": [
            "High Voltage Battery",
            "Inverter",
            "Charging Port",
            "Cables",
        ],
        "risk_factors": [
            "hv_battery_damage",
            "electrical_hazard",
        ],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.1,
        "base_risk_multiplier": 3.0,
    },
    "warning_triangle_holder": {
        "internal_components": [
            "Holder Bracket",
            "Triangle",
        ],
        "risk_factors": [],
        "typical_internal_depth_mm": 0,
        "structural_depth_threshold_mm": 0,
        "sensor_locations": [],
        "sensitivity_to_depth": 0.05,
        "base_risk_multiplier": 0.1,
    },
}

DAMAGE_TYPE_SEVERITY: Dict[str, Dict[str, Any]] = {
    "scratch": {
        "base_depth_risk": 0.2,
        "area_sensitivity": 0.3,
        "internal_damage_baseline": 0.05,
    },
    "dent": {
        "base_depth_risk": 0.6,
        "area_sensitivity": 0.7,
        "internal_damage_baseline": 0.35,
    },
    "glass_break": {
        "base_depth_risk": 0.4,
        "area_sensitivity": 0.5,
        "internal_damage_baseline": 0.25,
    },
    "replacement_required": {
        "base_depth_risk": 0.8,
        "area_sensitivity": 0.8,
        "internal_damage_baseline": 0.50,
    },
    "broken-part": {
        "base_depth_risk": 0.9,
        "area_sensitivity": 0.9,
        "internal_damage_baseline": 0.60,
    },
    "paint_damage": {
        "base_depth_risk": 0.1,
        "area_sensitivity": 0.2,
        "internal_damage_baseline": 0.03,
    },
    "crack": {
        "base_depth_risk": 0.5,
        "area_sensitivity": 0.4,
        "internal_damage_baseline": 0.20,
    },
}

RISK_THRESHOLDS = {
    "low_max": 0.25,
    "moderate_max": 0.50,
    "high_max": 0.75,
    "critical_min": 0.75,
}

DEPTH_SCORING_WEIGHTS = {
    "depth_score": 0.25,
    "area_score": 0.15,
    "deformation_score": 0.20,
    "location_score": 0.15,
    "damage_type_score": 0.10,
    "part_risk_score": 0.10,
    "sensor_proximity_score": 0.05,
}


# ------------------------------------ legacy multi-view / volume path ----
class MonoDepthConfig:
    """Settings for the Depth Anything V2 monocular estimator."""

    # HuggingFace model IDs — pick the variant that matches your VRAM budget.
    #   Small  ≈ 1.5 GB VRAM   |   Base ≈ 2.5 GB   |   Large ≈ 4 GB
    MODEL_VARIANTS = {
        "small": "depth-anything/Depth-Anything-V2-Small-hf",
        "base": "depth-anything/Depth-Anything-V2-Base-hf",
        "large": "depth-anything/Depth-Anything-V2-Large-hf",
    }
    DEFAULT_VARIANT = "small"  # Start small; switch to "large" when GPU allows

    DEVICE = "auto"  # "auto" → CUDA if available, else CPU

    # Relative-to-metric conversion defaults
    # Typical Indian car wheel diameter ≈ 600–650 mm
    DEFAULT_REFERENCE_SIZE_M = 0.63  # metres (avg wheel diameter)

    # Depth-map colourmap for visualisation
    COLORMAP = "inferno"  # matplotlib colourmap name


# ── 3D Gaussian Splatting (multi-view path) ─────────────────────────
class GaussianSplatConfig:
    """Settings for the COLMAP SfM + Nerfstudio Splatfacto path."""

    # Minimum number of input views required to enter the 3DGS path
    MIN_VIEWS = 3

    # COLMAP SfM settings
    SFM_FEATURE_TYPE = "sift"       # SIFT is the most robust
    SFM_MATCHER_TYPE = "exhaustive"  # Good for small image sets (<50)

    # Splatfacto training
    MAX_TRAIN_STEPS = 7_000         # Good quality in ~5–8 min on RTX 3060+
    USE_DEPTH_PRIOR = True          # Feed Depth Anything priors into GS loss
    DEPTH_LOSS_WEIGHT = 0.5         # Weight of depth-supervision term

    # Export
    EXPORT_FORMAT = "ply"           # Point-cloud format


# ── Volume engine ───────────────────────────────────────────────────
class VolumeConfig:
    """Settings for the damage-volume quantification engine."""

    # Voxel down-sampling resolution for point clouds (metres)
    VOXEL_SIZE_M = 0.0005  # 0.5 mm

    # RANSAC reference-surface fitting
    RANSAC_DISTANCE_THRESHOLD_M = 0.002   # 2 mm
    RANSAC_MIN_POINTS = 100
    RANSAC_N_ITERATIONS = 1_000

    # B-spline surface smoothing order
    BSPLINE_DEGREE = 3

    # Minimum deformation depth to count as damage (mm)
    MIN_DEFORMATION_DEPTH_MM = 0.5

    # Default camera intrinsics (for phones — overridden if EXIF is available)
    DEFAULT_FOCAL_LENGTH_PX = 1000.0  # Reasonable for a typical phone camera


# ===========================================================================
# M5 v4.0.0 - measurement, uncertainty, grading and performance constants.
# Every value here is asserted by backend/tests/test_m5_*.py.
# See M5_master_implementation_plan.docx sections 8, 13 and 15.
# ===========================================================================


class M5MeasurementConfig:
    """Geometry constants for the depth -> mm / cm3 chain (plan section 8.2)."""

    REFERENCE_RING_DILATE_PX = 9
    REFERENCE_RING_DILATE_ITERS = 3
    MIN_REFERENCE_PIXELS = 30
    SURFACE_FIT_DEGREE = 2

    # Robust outlier rejection on the reference ring before the least-squares
    # fit: pixels further than RING_REJECT_SIGMA robust-sigmas from the ring
    # median are dropped, so deformation that bleeds into the ring cannot drag
    # the baseline and manufacture a false measurement.
    RING_REJECT_SIGMA = 3.5
    RING_REJECT_ITERATIONS = 2

    DEPTH_PERCENTILE = 99.0                # robust peak: rejects single-pixel
                                           # speckle while tracking the bottom of
                                           # a dent far better than the mean
    MIN_ROI_PIXELS = 64
    MIN_DEFORMATION_MM = 0.5
    MAX_DEFORMATION_MM = 100.0
    MAX_VOLUME_CM3 = 500.0

    # A volume above this cannot be a panel deformation at all — it means the
    # surface fit produced an artefact, so the magnitude is withheld rather
    # than published. MAX_VOLUME_CM3 (500 cm³) remains the softer "unusually
    # large, confirm with a gauge" flag: a 15 cm diameter, 10 mm deep dent is
    # already ~1180 cm³, so 500 cm³ cannot be an impossibility ceiling.
    IMPOSSIBLE_VOLUME_CM3 = 20000.0

    # Depth variation tolerated across the reference band used to fit the
    # undamaged panel, in metres. The band is ~27 px wide, i.e. a few
    # centimetres of panel, so a healthy ring spreads by well under that.
    #
    # Measured on real inputs (backend/tests/test_m5_real_geometry.py asserts
    # the separation survives):
    #     healthy  0.226, 0.263 m   (p95-p5 of the trimmed band)
    #     failing  0.875, 0.879, 1.005 m  — these produced a 1111 mm "dent"
    # The ceiling sits 1.5x above the worst healthy band and 2.2x below the
    # worst failing one: wide enough not to reject curved panels, tight
    # enough that a band wrapping a window edge or the ground is refused.
    MAX_REFERENCE_SPREAD_M = 0.40

    VEHICLE_WIDTH_M = {"car": 1.8, "suv": 1.9, "truck": 2.0, "bus": 2.5,
                       "motorcycle": 0.8}
    DEFAULT_VEHICLE_WIDTH_M = 1.8


class M5ScaleConfig:
    """Image-plane scale ``s_px`` (metres per pixel) and depth rescaling.

    ``s_px`` converts pixel counts into millimetres and cubic centimetres. It
    is needed for area and volume, and it is *never* applied to a depth term.

    The pinhole relation gives it directly, with no assumption about the
    vehicle's real width::

        s_px = Z / f          Z = metric depth at the site (metres)
                              f = focal length in pixels (Depth Pro predicts it)

    ``FALLBACK_FOCAL_LENGTH_RATIO`` is used only when the model returns no
    focal length: ``f = ratio x image_width``, the usual phone-camera
    approximation. Because it *is* an approximation, the response reports
    ``scale_source`` so a reader can see which branch produced the numbers.
    """

    # Ratio of focal length to image width when the model cannot supply f.
    FALLBACK_FOCAL_LENGTH_RATIO = 1.0

    # Vehicle-width fallback for s_px when there is neither a focal length nor
    # a usable depth value: assume the vehicle occupies this share of the frame.
    FALLBACK_VEHICLE_FRAME_FRACTION = 0.70

    # Opt-in. See service.MetricDepthEstimator.estimate_metric_depth: this
    # rescales an already-metric depth map using an assumed focal length, so
    # leaving it on can only turn a correct absolute depth into a wrong one.
    ENABLE_VEHICLE_SCALE_CALIBRATION = False


class M5UncertaintyConfig:
    """Uncertainty model and measurement grading (plan section 8.3).

    Two distinct error terms matter and they are not interchangeable:

    ``SIGMA_ABS_M``   is the error in the absolute camera-to-panel distance Z.
                      It is large (tens of centimetres) because monocular
                      metric depth has scale-focal ambiguity. It is reported
                      alongside Z but it does NOT enter the dent-depth
                      interval, because a dent and the panel around it sit at
                      essentially the same distance: the systematic component
                      cancels in the difference.

    ``SIGMA_LOCAL_M`` is the local precision of the depth map over a small
                      patch - the quantity that actually limits how finely a
                      deformation can be measured. It is this term, plus the
                      reference-surface fit residual and a small-region
                      inflation term, that builds the reported interval.

    Both are PLACEHOLDERS until the M5-W20 calibration run replaces them with
    measured values. They are deliberately conservative so that the grade is
    not overstated before calibration exists.
    """

    SIGMA_ABS_M = {
        "depthpro": 0.050,
        "depth_anything_v2_metric": 0.080,
        "relative": None,
        "heuristic": None,
    }

    SIGMA_LOCAL_M = {
        "depthpro": 0.003,
        "depth_anything_v2_metric": 0.006,
        "relative": None,
        "heuristic": None,
    }

    # sigma_edge = EDGE_K * sigma_local * sqrt(MIN_ROI / |R|)  -- small-region
    # inflation of the local term. At |R| == MIN_ROI it equals EDGE_K*sigma_local.
    EDGE_K = 1.0

    Z_95 = 1.96
    REL_TOL = 0.25
    MIN_GRADEABLE_ROI_PIXELS = 64

    @classmethod
    def sigma_local_m(cls, depth_source_key: str):
        return cls.SIGMA_LOCAL_M.get(depth_source_key)

    @classmethod
    def sigma_abs_m(cls, depth_source_key: str):
        return cls.SIGMA_ABS_M.get(depth_source_key)


class M5Grade:
    MEASURABLE = "MEASURABLE"
    SCREENING = "SCREENING"
    QUALITATIVE = "QUALITATIVE"
    UNAVAILABLE = "UNAVAILABLE"
    ORDER = (MEASURABLE, SCREENING, QUALITATIVE, UNAVAILABLE)


class M5DepthSource:
    METRIC = "metric"
    RELATIVE = "relative"
    HEURISTIC = "heuristic"
    UNAVAILABLE = "unavailable"


class M5PerformanceBudget:
    """Targets from plan section 15. Asserted by the performance test."""

    M5_STAGE_MS = 1500
    DEPTH_INFERENCE_MS = 900
    FALLBACK_ENGINE_MS = 350
    FULL_PIPELINE_MS = 30000
    VRAM_PEAK_MB = 1600
    STARTUP_S = 10
