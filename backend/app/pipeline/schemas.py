"""
Shared Pipeline Schemas — Data structures passed between modules.
All schemas are JSON-serializable via Pydantic.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class PartInfo(BaseModel):
    """A detected vehicle part."""
    name: str
    bounding_box: List[float] = Field(description="[x1, y1, x2, y2]")
    confidence: float = 0.0
    mask_path: Optional[str] = None


class DamageInfo(BaseModel):
    """A detected damage instance."""
    model_config = {"protected_namespaces": ()}

    damage_class: Optional[str] = None
    damage_type: str  # Includes surface_damage from the selected six-class M4 model.
    severity: str = "moderate"  # minor, moderate, severe, totalled
    severity_score: float = 0.5  # 0.0 - 1.0
    part: str = "unknown"
    bounding_box: List[float] = Field(default_factory=list, description="[x1, y1, x2, y2]")
    area_percentage: float = 0.0
    confidence: float = 0.0
    mask_path: Optional[str] = None
    model_source: str = "unknown"  # yolo, maskrcnn, ensemble, fallback


class SeverityInfo(BaseModel):
    """Severity assessment for overall damage."""
    severity_score: float = 0.0  # 0.0 - 1.0
    severity_level: str = "low"  # low, medium, high, critical
    damage_count: int = 0
    total_area_percentage: float = 0.0
    critical_parts_affected: List[str] = Field(default_factory=list)


class CostLineItem(BaseModel):
    """A single cost line item."""
    part: str
    damage_type: str
    repair_cost: float = 0.0
    replace_cost: float = 0.0
    recommended_action: str = "repair"  # repair, replace, repaint
    depreciation_pct: float = 0.0
    final_cost: float = 0.0
    source_citation: str = ""


class DepthDamageInfo(BaseModel):
    """Per-damage depth/volume measurement from M5."""
    damage_index: int = -1
    damage_type: str = "unknown"
    part: str = "unknown"
    deformation_depth_mm: float = 0.0
    damage_volume_cm3: float = 0.0
    mean_depth_mm: float = 0.0
    max_depth_mm: float = 0.0
    affected_area_mm2: float = 0.0


class DepthEstimationInfo(BaseModel):
    """M5 depth estimation result."""
    method: str = "none"  # "monocular", "gaussian_splatting", "none"
    depth_map_path: Optional[str] = None
    depth_colorized_path: Optional[str] = None
    point_cloud_path: Optional[str] = None
    total_volume_cm3: float = 0.0
    max_deformation_depth_mm: float = 0.0
    num_views_used: int = 0
    num_damages_measured: int = 0
    per_damage: List[DepthDamageInfo] = Field(default_factory=list)
    active_methods: List[str] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Unified result from the full pipeline."""
    claim_id: str = ""
    pipeline_version: str = "1.0.0"

    # Per-module outputs
    quality_gate: Dict[str, Any] = Field(default_factory=dict)
    vehicle_id: Dict[str, Any] = Field(default_factory=dict)
    parts: List[PartInfo] = Field(default_factory=list)
    damages: List[DamageInfo] = Field(default_factory=list)
    severity: SeverityInfo = Field(default_factory=SeverityInfo)
    depth_estimation: Dict[str, Any] = Field(default_factory=dict)
    cost: Dict[str, Any] = Field(default_factory=dict)
    report: Dict[str, Any] = Field(default_factory=dict)

    # Pipeline metadata
    modules_executed: List[str] = Field(default_factory=list)
    modules_skipped: List[str] = Field(default_factory=list)
    modules_failed: List[str] = Field(default_factory=list)
    total_time_ms: float = 0.0
    errors: List[str] = Field(default_factory=list)
