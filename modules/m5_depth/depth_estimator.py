"""
M5 — 3D Damage Depth Estimation & Internal Damage Analysis (v4.0.0).

Multi-stage pipeline (plan section 7):

    1. ROI construction      damage polygon ∩ M3 part mask ∩ M2 vehicle box,
                             plus a panel-constrained reference ring
    2. Metric depth          Apple Depth Pro (metric, metres) or an explicitly
                             labelled fallback
    3. Geometry              reference-surface fit → Δz in mm, volume in cm³,
                             area in mm², with a fit residual for uncertainty
    4. Feature normalisation dimensionless, bounded, non-constant features
    5. Internal-damage risk  knowledge-base priors × corrected features
    6. Response assembly     one schema for the pipeline, the API and the UI

Two invariants are enforced here and pinned by backend/tests/test_m5_*:

  * **units** — a depth difference is in metres and is converted with a single
    factor of 1000; the image-plane scale ``s_px`` is applied *only* when
    integrating area and volume, never to a depth term. (M5 v3 multiplied
    metres by metres-per-pixel, understating dent depth ~444×.)
  * **honesty** — no millimetre or cubic-centimetre value is published without
    an uncertainty interval and a measurement grade; when the depth source is
    not metric the magnitude is withheld rather than fabricated.
"""
import cv2
import base64
import numpy as np
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field

from .m5_config import (
    PART_KNOWLEDGE, DAMAGE_TYPE_SEVERITY, RISK_THRESHOLDS,
    DEPTH_SCORING_WEIGHTS, M5_OUTPUT_DIR,
    M5DepthSource, M5Grade, M5MeasurementConfig as Meas,
    M5UncertaintyConfig as Unc, M5ScaleConfig,
)
from .roi import build_damage_roi, build_part_mask
from .metric_volume_engine import MetricVolumeCalculator, GeometryMeasurement
from .features import Measurement, assemble_measurement, worst_grade
from .schema import (
    MODULE_ID as SCHEMA_MODULE_ID,
    MODULE_VERSION as SCHEMA_MODULE_VERSION,
    build_m5_response,
)

logger = logging.getLogger(__name__)


@dataclass
class DamageAnalysis:
    damage_index: int
    damage_type: str
    part_name: str
    confidence: float
    bbox: List[float]
    polygon: Optional[List] = None
    mask_area_px: int = 0
    relative_depth: float = 0.0
    depth_range_mm: Tuple[float, float] = (0.0, 0.0)
    deformation_area_pct: float = 0.0
    surface_deformation_score: int = 0
    baseline_deviation_mm: float = 0.0
    local_curvature: float = 0.0
    internal_damage_probability: float = 0.0
    risk_level: str = "UNKNOWN"
    reasoning_factors: List[str] = field(default_factory=list)
    possible_internal_components: List[str] = field(default_factory=list)
    uncertainty: Dict[str, float] = field(default_factory=dict)
    uncertainty_score: float = 0.0
    # v4: the graded measurement this analysis was built from.
    measurement: Optional[Measurement] = None
    measurement_grade: str = M5Grade.UNAVAILABLE


class DepthEstimator:
    MODULE_ID = SCHEMA_MODULE_ID
    MODULE_NAME = "3D Damage Depth Estimation"
    VERSION = SCHEMA_MODULE_VERSION   # 4.0.0

    _instance: Optional["DepthEstimator"] = None

    def __new__(cls) -> "DepthEstimator":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._metric_depth = None
        # Populated per request by _estimate_depth; read by health checks and
        # by the response so ``method`` always tells the truth.
        self.last_depth_method: str = "none"
        self.last_depth_source: str = M5DepthSource.UNAVAILABLE
        self.last_scale_source: str = "unavailable"
        self.last_inference_device: Optional[str] = None
        self.last_fallback_device: Optional[str] = None
        self.last_fallback_reason: Optional[str] = None
        self._init_metric_depth()

    def _init_metric_depth(self):
        # NOTE: model_type must name a real branch in MetricDepthEstimator.
        # It used to be "zoedepth", which matched no branch and fell through to
        # DepthPro while logging something else entirely.
        try:
            from .service import MetricDepthEstimator
            self._metric_depth = MetricDepthEstimator(model_type="depthpro")
            if not self._metric_depth.is_available():
                logger.warning("[M5] metric depth model not available")
                self._metric_depth = None
            else:
                logger.info(
                    "[M5] metric depth ready: %s on %s",
                    getattr(self._metric_depth, "model_type", "?"),
                    getattr(self._metric_depth, "device", "?"),
                )
        except Exception as e:
            logger.warning(f"[M5] metric depth init failed: {e}")
            self._metric_depth = None

    def estimate(
        self,
        image: np.ndarray,
        damages: List[Dict[str, Any]],
        vehicle_info: Optional[Dict[str, Any]] = None,
        parts: Optional[List[Dict[str, Any]]] = None,
        severity: Optional[Dict[str, Any]] = None,
        all_images: Optional[List[np.ndarray]] = None,
        all_image_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        start = time.time()
        session_id = str(uuid.uuid4())[:8]

        self._clear_gpu_cache()

        result = self._run_pipeline(image, damages, vehicle_info, parts, severity, session_id)

        result["module_id"] = self.MODULE_ID
        result["module_version"] = self.VERSION
        result["inference_time_ms"] = round((time.time() - start) * 1000, 1)

        self._clear_gpu_cache()

        self._log_result(result)
        return result

    # ── depth source helpers ────────────────────────────────────────────
    @staticmethod
    def _depth_key(depth_source: str, depth_method: str) -> Optional[str]:
        """Config key for the uncertainty tables, or None when not metric."""
        if depth_source != M5DepthSource.METRIC:
            return None
        return depth_method if depth_method in Unc.SIGMA_LOCAL_M else "depthpro"

    @staticmethod
    def _vehicle_width_m(vehicle_info: Optional[Dict[str, Any]]) -> float:
        info = vehicle_info or {}
        for key in ("vehicle_width_m", "width_m"):
            value = info.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return float(value)
        vtype = str(info.get("vehicle_type", "car")).lower()
        return Meas.VEHICLE_WIDTH_M.get(vtype, Meas.DEFAULT_VEHICLE_WIDTH_M)

    @staticmethod
    def _site_depth(depth_map: np.ndarray, roi) -> float:
        """Median metric depth over the undamaged reference ring.

        This is the panel-to-camera distance ``Z`` that goes into
        ``s_px = Z / f``. The ring is preferred over the ROI so that a deep
        dent cannot pull up the scale used to measure it; the ROI and then the
        whole frame are fallbacks. Returns 0.0 when nothing usable is found,
        which makes ``_pixel_scale`` fall through to its next branch instead of
        inventing a distance.
        """
        depth = np.asarray(depth_map, dtype=np.float64)
        if depth.ndim != 2 or depth.size == 0:
            return 0.0

        candidates = [getattr(roi, "ring", None), getattr(roi, "mask", None)]
        for cand in candidates:
            if cand is None:
                continue
            m = np.asarray(cand).astype(bool)
            if m.shape != depth.shape or not m.any():
                continue
            values = depth[m]
            values = values[np.isfinite(values) & (values > 0.05)]
            if values.size:
                return float(np.median(values))

        values = depth[np.isfinite(depth) & (depth > 0.05)]
        return float(np.median(values)) if values.size else 0.0

    def _run_pipeline(
        self,
        image: np.ndarray,
        damages: List[Dict[str, Any]],
        vehicle_info: Optional[Dict[str, Any]],
        parts: Optional[List[Dict[str, Any]]],
        severity: Optional[Dict[str, Any]],
        session_id: str,
    ) -> Dict[str, Any]:
        t_start = time.time()
        stages: Dict[str, float] = {}
        _last = {"t": t_start}

        def _mark(name: str) -> None:
            """Record the duration of the stage that just finished."""
            now = time.time()
            stages[name] = round((now - _last["t"]) * 1000, 1)
            _last["t"] = now

        # ── empty input: say so, do not render 0.00 mm ──────────────────
        if not damages:
            _mark("total")
            return build_m5_response(
                [],
                depth_source=M5DepthSource.UNAVAILABLE,
                depth_method="none",
                active_methods=[],
                status="success",
                warnings=["no damage regions supplied"],
                stage_timings_ms=stages,
            )

        # ── Stage A: correlate M3 parts with M4 damages ──────────────────
        correlated = self._correlate_m3_m4(damages, parts)
        _mark("correlate")
        if not correlated:
            logger.warning("[M5] No valid damage-part correlations")
            _mark("total")
            return build_m5_response(
                [],
                depth_source=M5DepthSource.UNAVAILABLE,
                depth_method="none",
                active_methods=[],
                status="success",
                warnings=["no valid damage-part correlations"],
                stage_timings_ms=stages,
            )

        m4_severity_level = (severity or {}).get("severity_level", "moderate")
        m4_severity_score = (severity or {}).get("severity_score", 0.5)

        # ── Stage B: metric depth ────────────────────────────────────────
        depth_map, depth_method, depth_source, depth_ms, focal_px = self._estimate_depth(
            image, vehicle_info
        )
        stages["depth"] = round(depth_ms, 1)
        _mark("depth_total")
        self.last_depth_method = depth_method
        self.last_depth_source = depth_source

        # ── Stage C: context for the image-plane scale ───────────────────
        # ``s_px`` is resolved *per damage* in stage D: it depends on Z, the
        # panel depth at that specific site, so one global value would be
        # wrong wherever the panel is not at the median distance.
        vehicle_bbox = vehicle_info.get("bounding_box") if vehicle_info else None
        vehicle_width_m = self._vehicle_width_m(vehicle_info)
        scale_sources: List[str] = []
        scale_values: List[float] = []
        _mark("scale")

        # For a relative depth map the absolute mm are meaningless but the
        # *shape* still is: deformation normalised by the panel's own depth
        # span is a real, dimensionless quantity.
        rel_span_m = float(np.ptp(depth_map)) if depth_map is not None else 0.0
        if not np.isfinite(rel_span_m) or rel_span_m <= 0:
            rel_span_m = 0.0

        # ── Stage D: ROI construction + geometry, per damage ─────────────
        h, w = image.shape[:2]
        calculator = MetricVolumeCalculator()
        depth_key = self._depth_key(depth_source, depth_method)

        measurements: List[Measurement] = []
        analyses: List[DamageAnalysis] = []

        for item in correlated:
            part_mask = build_part_mask((h, w), parts, item.get("part_name", ""))
            roi = build_damage_roi(
                (h, w),
                item["damage"],
                part_mask=part_mask,
                vehicle_bbox=vehicle_bbox,
                index=int(item["damage_index"]),
            )
            # Panel depth at this site — the Z in s_px = Z / f. Taken from the
            # reference ring (undamaged panel) so a deep dent cannot skew the
            # scale used to measure itself.
            roi_depth = self._site_depth(depth_map, roi)
            pixel_to_meter, scale_source = self._pixel_scale(
                image,
                reference_depth_m=roi_depth,
                focal_length_px=focal_px,
                vehicle_bbox=vehicle_bbox,
                vehicle_info=vehicle_info,
            )
            if scale_source not in scale_sources:
                scale_sources.append(scale_source)
            scale_values.append(float(pixel_to_meter))

            geom = calculator.measure_damage(
                depth_map, roi, pixel_to_meter=pixel_to_meter
            )
            measurement = assemble_measurement(
                geom,
                depth_source=depth_source,
                depth_key=depth_key,
                panel_area_px=roi.panel_area_px,
                pixel_to_meter=pixel_to_meter,
                depth_map=depth_map,
                roi_mask=roi.mask,
                vehicle_width_m=vehicle_width_m,
            )
            # Relative (affine-invariant) depth has no millimetre scale, but
            # deformation expressed as a fraction of the panel's own depth
            # span is still a real, dimensionless quantity.
            rel_norm = 0.0
            if depth_source == M5DepthSource.RELATIVE and rel_span_m > 0:
                rel_norm = float(
                    np.clip((geom.depth_p95_mm / 1000.0) / rel_span_m, 0.0, 1.0)
                )
            measurements.append(measurement)
            analyses.append(
                self._analyze_measured(
                    item,
                    measurement,
                    depth_source=depth_source,
                    rel_norm=rel_norm,
                    m4_severity_level=m4_severity_level,
                    m4_severity_score=m4_severity_score,
                )
            )
        _mark("geometry")

        # ── Stage E: vehicle-level risk ──────────────────────────────────
        vehicle_risk = self._aggregate_risk(analyses)
        _mark("risk")

        # ── Stage F: visualisations ──────────────────────────────────────
        vis_b64 = self._generate_visualizations_b64(image, depth_map, analyses, session_id)
        _mark("visualisations")

        # ── Stage G: assemble the one response ───────────────────────────
        binary = vehicle_risk >= 0.50
        internal = {
            "analyses": [self._analysis_to_dict(a) for a in analyses],
            "vehicle_level_internal_damage_risk": vehicle_risk,
            "has_internal_damage_detected": binary,
            "binary_classification": {
                "has_internal_damage": binary,
                "label": "INTERNAL_DAMAGE_DETECTED" if binary else "NO_INTERNAL_DAMAGE",
                "threshold": 0.50,
                "confidence": round(vehicle_risk, 3),
            },
            "damages": damages,
            "risk_level": self._classify_risk(vehicle_risk),
        }

        warnings: List[str] = []
        status = "success"
        if depth_source == M5DepthSource.HEURISTIC:
            status = "degraded"
            warnings.append(
                "metric depth model unavailable — a perspective heuristic stood in, "
                "so no deformation magnitudes are reported"
            )
        elif depth_source == M5DepthSource.RELATIVE:
            warnings.append(
                "depth model produced relative (non-metric) depth — deformation "
                "magnitudes are withheld; only their shape informs the risk score"
            )
        elif depth_source == M5DepthSource.UNAVAILABLE:
            status = "degraded"
            warnings.append("no depth model produced a depth map")

        active: List[str] = []
        if depth_source == M5DepthSource.METRIC:
            active.append("metric_depth")
        elif depth_source == M5DepthSource.RELATIVE:
            active.append("relative_depth")
        active.append("surface_geometry")
        active.append("internal_risk")
        if any(m.measured for m in measurements):
            active.append("metric_volume")

        _mark("assembly")
        depth_path = M5_OUTPUT_DIR / f"{session_id}_depth.png"
        resp = build_m5_response(
            measurements,
            depth_source=depth_source,
            depth_method=depth_method,
            active_methods=active,
            internal_damage=internal,
            depth_map_path=str(depth_path) if depth_path.exists() else None,
            images=vis_b64,
            damages=damages,
            damages_used=len(damages),
            inference_time_ms=(time.time() - t_start) * 1000,
            stage_timings_ms=stages,
            warnings=warnings,
            status=status,
        )
        scale_source = ",".join(scale_sources) if scale_sources else "unavailable"
        self.last_scale_source = scale_source
        resp["scale_source"] = scale_source
        resp["scale_factor_m_per_px"] = round(
            float(np.median(scale_values)), 8
        ) if scale_values else None
        resp["focal_length_px"] = round(float(focal_px), 2) if focal_px else None
        resp["inference_device"] = self.last_inference_device
        resp["fallback_device"] = self.last_fallback_device
        resp["fallback_reason"] = self.last_fallback_reason
        resp["depth_reference_m"] = None
        resp["num_damages_analyzed"] = len(analyses)
        resp["overall_grades"] = [m.grade for m in measurements]
        return resp

    def _analyze_measured(
        self,
        item: Dict[str, Any],
        measurement: Measurement,
        depth_source: str,
        rel_norm: float,
        m4_severity_level: str,
        m4_severity_score: float,
    ) -> DamageAnalysis:
        """Run the internal-damage risk model on corrected, bounded features.

        v3 fed this model three constants (plan section 5.4): a mean/median ratio
        that is 1 by construction, a deformation score clamped to its floor, and
        a curvature taken along a flattened array. The score it produced was
        therefore driven almost entirely by the static priors. Each input below
        now varies with the actual geometry — and when the depth source cannot
        support a claim, the depth-driven inputs are set to zero rather than
        filled with a plausible-looking number.
        """
        damage = item["damage"]
        part_name = item["part_name"]
        bbox = damage.get("bounding_box", [])
        raw_cls = damage.get("raw_damage_class", damage.get("damage_type", ""))
        feats = measurement.features
        geometric_only = depth_source in (M5DepthSource.UNAVAILABLE, M5DepthSource.HEURISTIC)

        # Area is geometric (ROI pixels / panel pixels) — valid for any source.
        area_pct = feats.get("deformation_pct_of_panel", 0.0)

        if depth_source == M5DepthSource.METRIC:
            # Millimetre-based features from the calibrated path.
            deformation_norm = feats.get("deformation_norm", 0.0)
            baseline_mm = float(measurement.deformation_depth_mm or 0.0)
            curvature = feats.get("curvature_mm_inv", 0.0)
            depth_range = measurement.interval_mm
        elif depth_source == M5DepthSource.RELATIVE:
            # Affine-invariant depth: the shape is real, the scale is not.
            # rel_norm is deformation ÷ the panel's own depth span.
            deformation_norm = float(np.clip(rel_norm, 0.0, 1.0))
            baseline_mm = 0.0
            curvature = feats.get("curvature_mm_inv", 0.0)
            depth_range = (None, None)
        else:
            deformation_norm = 0.0
            baseline_mm = 0.0
            curvature = 0.0
            depth_range = (None, None)

        surface_score = int(round(np.clip(deformation_norm, 0.0, 1.0) * 100))

        part_data = item.get("part_data") or {}
        internal_prob, risk_level, reasoning = self._predict_internal_damage(
            part_name, raw_cls, deformation_norm, area_pct,
            surface_score, baseline_mm, curvature, bbox,
            part_data.get("bounding_box"),
            m4_severity_level, m4_severity_score,
        )

        if geometric_only:
            reasoning.append(
                "Depth-driven features withheld: depth source is %r" % depth_source
            )
        if depth_source == M5DepthSource.RELATIVE:
            reasoning.append(
                "Depth features normalised by the panel depth span (relative depth map)"
            )
        if measurement.warnings:
            reasoning.append("Measurement warnings: %s" % "; ".join(
                w for w in measurement.warnings if w)[:300])

        components = self._get_possible_components(part_name, raw_cls, internal_prob)

        uncertainty = self._compute_uncertainty(measurement)

        return DamageAnalysis(
            damage_index=item["damage_index"],
            damage_type=damage.get("damage_type", "unknown"),
            part_name=part_name,
            confidence=damage.get("confidence", 0.5),
            bbox=bbox,
            polygon=damage.get("polygon"),
            mask_area_px=measurement.num_pixels,
            relative_depth=deformation_norm,
            depth_range_mm=(
                float(depth_range[0]) if depth_range[0] is not None else 0.0,
                float(depth_range[1]) if depth_range[1] is not None else 0.0,
            ),
            deformation_area_pct=area_pct,
            surface_deformation_score=surface_score,
            baseline_deviation_mm=baseline_mm,
            local_curvature=curvature,
            internal_damage_probability=internal_prob,
            risk_level=risk_level,
            reasoning_factors=reasoning,
            possible_internal_components=components,
            uncertainty=uncertainty,
            uncertainty_score=uncertainty.get("overall", 0.5),
            measurement=measurement,
            measurement_grade=measurement.grade,
        )

    def _correlate_m3_m4(
        self,
        damages: List[Dict[str, Any]],
        parts: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        correlated = []
        parts_list = parts or []

        for i, dmg in enumerate(damages):
            dmg_bbox = dmg.get("bounding_box", [])
            if len(dmg_bbox) < 4:
                continue

            dmg_center = (
                (dmg_bbox[0] + dmg_bbox[2]) / 2,
                (dmg_bbox[1] + dmg_bbox[3]) / 2,
            )

            matched_part = self._find_matching_part(dmg_center, dmg_bbox, parts_list, dmg)
            part_name = matched_part.get("name", "vehicle_body") if matched_part else "vehicle_body"

            if not matched_part and parts_list:
                part_name = self._infer_part_from_damage_type(dmg.get("damage_type", ""))

            correlated.append({
                "damage": dmg,
                "damage_index": i,
                "part_name": part_name,
                "part_data": matched_part,
            })

        return correlated

    def _find_matching_part(
        self,
        dmg_center: Tuple[float, float],
        dmg_bbox: List[float],
        parts: List[Dict[str, Any]],
        damage: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        raw_cls = damage.get("raw_damage_class", "")

        implied = self._get_implied_part(raw_cls)

        best_match = None
        best_score = 0.0
        implied_match = None
        implied_score = 0.0

        for part in parts:
            p_name = part.get("name", "").lower()
            p_bbox = part.get("bounding_box", [])
            if len(p_bbox) < 4:
                continue

            # Compute overlap score
            overlap = self._compute_bbox_overlap(dmg_bbox, p_bbox)
            # Check center containment
            px1, py1, px2, py2 = p_bbox
            cx, cy = dmg_center
            contains = px1 <= cx <= px2 and py1 <= cy <= py2

            score = overlap * 2.0 + (1.0 if contains else 0.0)

            if implied and self._part_matches_implied(p_name, implied) and score > implied_score:
                implied_match = part
                implied_score = score

            if score > best_score:
                best_score = score
                best_match = part

        # Prefer a semantically compatible part, but only when it overlaps the
        # damage ROI. Loose substring matching without spatial evidence caused
        # tire detections to inherit unrelated bumper/trim regions.
        if implied_match is not None and implied_score > 0.3:
            return implied_match
        return best_match if best_score > 0.3 else None

    @staticmethod
    def _part_matches_implied(part_name: str, implied: str) -> bool:
        aliases = {
            "tire": ("tire", "tyre", "wheel"),
            "rear_bumper": ("rear_bumper", "bumper_rear"),
            "front_bumper": ("front_bumper", "bumper_front"),
            "rear_window": ("rear_window", "back_glass"),
            "windshield": ("windshield", "front_glass"),
        }
        tokens = aliases.get(implied, (implied,))
        return any(token in part_name for token in tokens)

    def _get_implied_part(self, raw_cls: str) -> Optional[str]:
        mapping = {
            "door": "door", "fender": "fender", "headlight": "headlight",
            "taillight": "taillight", "mirror": "mirror", "windshield": "windshield",
            "rear_window": "rear_window", "hood": "hood", "trunk": "trunk",
            "front_bumper": "front_bumper", "rear_bumper": "rear_bumper", "roof": "roof",
            "tire_flat": "tire",
        }
        return mapping.get(raw_cls)

    def _infer_part_from_damage_type(self, damage_type: str) -> str:
        """Neutral fallback when M3 detected parts but none matched this damage.

        Deliberately does not guess a specific panel: attributing damage to the
        wrong part would pull the wrong knowledge-base prior into the risk
        model, which is worse than admitting the part is unknown.
        """
        return "vehicle_body"

    def _compute_bbox_overlap(self, bbox_a: List[float], bbox_b: List[float]) -> float:
        x1 = max(bbox_a[0], bbox_b[0])
        y1 = max(bbox_a[1], bbox_b[1])
        x2 = min(bbox_a[2], bbox_b[2])
        y2 = min(bbox_a[3], bbox_b[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = max(1, (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1]))
        area_b = max(1, (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1]))

        return inter / min(area_a, area_b)

    #: Models that emit absolute, calibrated depth in metres. Anything else is
    #: treated as relative and may not produce a published measurement.
    METRIC_MODELS = frozenset(
        {
            "depthpro",
            "depth_anything_v2_metric",
            "depth_anything_v2_metric_outdoor",
            "depth_anything_v2_metric_indoor",
        }
    )

    def _estimate_depth(
        self, image: np.ndarray, vehicle_info: Optional[Dict[str, Any]]
    ) -> Tuple[np.ndarray, str, str, float, float]:
        """Run the depth stage.

        Returns ``(depth_map, method, depth_source, elapsed_ms,
        focal_length_px)``. The ``method`` string is the model that actually
        produced the array — a fallback never reports itself as the primary
        engine — ``depth_source`` decides whether magnitudes may be published
        at all (plan section 8.5), and ``focal_length_px`` is the model's own
        focal-length prediction in pixels, which turns the image-plane scale
        from a guess into ``s_px = Z / f``.
        """
        t0 = time.time()

        if self._metric_depth is not None:
            try:
                vehicle_bbox = vehicle_info.get("bounding_box") if vehicle_info else None
                result = self._metric_depth.estimate_metric_depth(
                    image, vehicle_bbox=vehicle_bbox
                )
                self.last_inference_device = result.get("device")
                self.last_fallback_device = result.get("fallback_device")
                self.last_fallback_reason = result.get("fallback_reason")
                dmap = result.get("depth_metric")
                method = str(
                    result.get("method")
                    or getattr(self._metric_depth, "model_type", "unknown")
                )
                if dmap is not None and getattr(dmap, "size", 0) > 0:
                    dmap = np.asarray(dmap, dtype=np.float64)
                    if np.isfinite(dmap).any():
                        source = (
                            M5DepthSource.METRIC
                            if method in self.METRIC_MODELS
                            else M5DepthSource.RELATIVE
                        )
                        if source != M5DepthSource.METRIC:
                            logger.warning(
                                "[M5] depth model %r is not metric — magnitudes "
                                "will be withheld", method,
                            )
                        return dmap, method, source, (time.time() - t0) * 1000, float(
                            getattr(self._metric_depth, "focal_length_px", 0.0) or 0.0
                        )
            except Exception as e:
                logger.error(f"[M5] Depth estimation failed: {e}")

        logger.warning(
            "[M5] using the perspective heuristic — NO measurements will be published"
        )
        return (
            self._generate_monocular_depth_map(image),
            "perspective_heuristic",
            M5DepthSource.HEURISTIC,
            (time.time() - t0) * 1000,
            0.0,
        )

    def _generate_monocular_depth_map(self, image: np.ndarray) -> np.ndarray:
        """Last-resort pseudo-depth from image perspective — NOT a measurement.

        This array is a heuristic: it is built from the vertical image
        coordinate plus a Sobel-gradient term. It has no physical meaning, and
        everything downstream keys off ``depth_source='heuristic'`` so that no
        millimetre or cubic-centimetre value derived from it is ever published.
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        y_coords = np.linspace(0.8, 0.2, h)[:, None]
        depth_base = np.tile(y_coords, (1, w)) * 3.3 + 1.2

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        grad_mag = np.sqrt(gx**2 + gy**2)
        grad_smooth = cv2.GaussianBlur(grad_mag, (25, 25), 0)

        g_min, g_max = np.percentile(grad_smooth, 5), np.percentile(grad_smooth, 95)
        grad_norm = np.clip((grad_smooth - g_min) / max(g_max - g_min, 1e-5), 0, 1)

        depth_map = depth_base - (grad_norm * 0.85)
        return depth_map.astype(np.float32)

    def _pixel_scale(
        self,
        image: np.ndarray,
        reference_depth_m: float,
        focal_length_px: float,
        vehicle_bbox: Optional[List[float]],
        vehicle_info: Optional[Dict[str, Any]],
    ) -> Tuple[float, str]:
        """Image-plane scale ``s_px``: **metres per pixel**, and its source.

        ``s_px`` converts pixel counts into millimetres and cubic centimetres.
        It is never applied to a depth term — depth is already in metres, and
        doing so was the ~444× understatement that made v3's figures
        meaningless.

        Branches, best first; the response reports which one was used so a
        reader can tell a measurement from an approximation:

        1. ``Z / f`` — the pinhole relation using the depth model's *own*
           predicted focal length and the actual panel depth at this site.
           Assumes nothing about the vehicle's real size.
        2. known vehicle width across a supplied bounding box — needs no focal
           length, but assumes a nominal width for the vehicle class.
        3. ``Z / f`` with an assumed ``f = image_width``.
        4. the vehicle occupies a nominal share of the frame — a pure guess.
        """
        w = int(image.shape[1])

        if (
            focal_length_px
            and focal_length_px > 1.0
            and reference_depth_m
            and reference_depth_m > 0.05
        ):
            return reference_depth_m / float(focal_length_px), "pinhole_Z_over_f"

        if vehicle_bbox and len(vehicle_bbox) >= 4:
            vx1, _, vx2, _ = [int(v) for v in vehicle_bbox]
            vehicle_width_px = max(vx2 - vx1, 10)
            return (
                self._vehicle_width_m(vehicle_info) / vehicle_width_px,
                "vehicle_width_reference",
            )

        if reference_depth_m and reference_depth_m > 0.05:
            f_assumed = M5ScaleConfig.FALLBACK_FOCAL_LENGTH_RATIO * w
            return reference_depth_m / f_assumed, "pinhole_assumed_focal_length"

        # No usable depth at all — the shape of the frame is all we have.
        vehicle_width_px = max(
            int(w * M5ScaleConfig.FALLBACK_VEHICLE_FRAME_FRACTION), 10
        )
        return (
            self._vehicle_width_m(vehicle_info) / vehicle_width_px,
            "fallback_image_fraction",
        )

    def _predict_internal_damage(
        self,
        part_name: str,
        damage_type: str,
        relative_depth: float,
        area_pct: float,
        surface_score: int,
        baseline_mm: float,
        curvature: float,
        bbox: List[float],
        part_bbox: Optional[List[float]],
        m4_severity_level: str,
        m4_severity_score: float,
    ) -> Tuple[float, str, List[str]]:
        part_key = self._normalize_part_name(part_name)
        part_info = PART_KNOWLEDGE.get(part_key, {})
        damage_info = DAMAGE_TYPE_SEVERITY.get(damage_type, DAMAGE_TYPE_SEVERITY["dent"])

        reasoning = []

        depth_risk = self._score_depth_risk(relative_depth, part_info, damage_info)
        area_risk = self._score_area_risk(area_pct, damage_info)
        deformation_risk = self._score_deformation_risk(surface_score, damage_info)
        location_risk = self._score_location_risk(bbox, part_info)
        damage_type_risk = self._score_damage_type_risk(damage_type, damage_info)
        part_risk = self._score_part_risk(part_info)
        sensor_risk = self._score_sensor_risk(bbox, part_bbox, part_info)

        weights = DEPTH_SCORING_WEIGHTS

        m4_severity_bonus = 0.0
        if m4_severity_level == "severe":
            m4_severity_bonus = 0.15
            reasoning.append(f"M4 classified damage as SEVERE (score: {m4_severity_score:.2f})")
        elif m4_severity_level == "totalled":
            m4_severity_bonus = 0.25
            reasoning.append(f"M4 classified damage as TOTALLED (score: {m4_severity_score:.2f})")

        weighted_score = (
            depth_risk * weights["depth_score"]
            + area_risk * weights["area_score"]
            + deformation_risk * weights["deformation_score"]
            + location_risk * weights["location_score"]
            + damage_type_risk * weights["damage_type_score"]
            + part_risk * weights["part_risk_score"]
            + sensor_risk * weights["sensor_proximity_score"]
            + m4_severity_bonus
        )

        if depth_risk > 0.7:
            reasoning.append(f"High depth deformation detected (score: {depth_risk:.2f})")
        if area_risk > 0.6:
            reasoning.append(f"Large affected area (score: {area_risk:.2f})")
        if deformation_risk > 0.5:
            reasoning.append(f"Significant surface deformation (score: {deformation_risk:.2f})")
        if sensor_risk > 0.3:
            reasoning.append("Damage near sensor/electronic component zone")

        # Surface-only damages (scratches, minor paint) do not cause internal structural damage UNLESS overall severity is severe/totalled
        is_structural_part = part_key in ("roof", "b_pillar", "hood", "hood_bonnet", "front_fender", "front_bumper", "rear_bumper", "rocker_panel_running_board")

        if damage_type in ("scratch", "paint_damage", "minor_scratch") and m4_severity_level not in ("severe", "totalled"):
            internal_prob = min(weighted_score * 0.4, 0.25)
        elif damage_type == "glass_break" and not is_structural_part and m4_severity_level not in ("severe", "totalled"):
            internal_prob = min(weighted_score * 0.5, 0.35)
        elif surface_score < 30 and baseline_mm < 8.0 and m4_severity_level not in ("severe", "totalled") and not is_structural_part:
            # Shallow dent without significant frame displacement
            internal_prob = min(weighted_score * 0.6, 0.38)
        else:
            internal_prob = min(max(weighted_score, 0.0), 1.0)

        risk_level = self._classify_risk(internal_prob)

        return internal_prob, risk_level, reasoning

    def _normalize_part_name(self, name: str) -> str:
        normalized = name.lower().replace(" ", "_").replace("-", "_")
        for key in PART_KNOWLEDGE:
            if key in normalized or normalized in key:
                return key
        return normalized

    def _score_depth_risk(
        self, relative_depth: float, part_info: Dict, damage_info: Dict
    ) -> float:
        base = damage_info.get("base_depth_risk", 0.5)
        sensitivity = part_info.get("sensitivity_to_depth", 0.7)
        depth_score = min(relative_depth * 1.5, 1.0)
        return depth_score * base * sensitivity

    def _score_area_risk(self, area_pct: float, damage_info: Dict) -> float:
        area_sensitivity = damage_info.get("area_sensitivity", 0.5)
        normalized_area = min(area_pct / 15.0, 1.0)
        return normalized_area * area_sensitivity

    def _score_deformation_risk(self, surface_score: int, damage_info: Dict) -> float:
        return min(surface_score / 100.0, 1.0)

    def _score_location_risk(self, bbox: List[float], part_info: Dict) -> float:
        if not bbox or len(bbox) < 4:
            return 0.5
        return 0.5

    def _score_damage_type_risk(self, damage_type: str, damage_info: Dict) -> float:
        return damage_info.get("internal_damage_baseline", 0.3)

    def _score_part_risk(self, part_info: Dict) -> float:
        return part_info.get("base_risk_multiplier", 0.7)

    def _score_sensor_risk(self, dmg_bbox: List[float], part_bbox: Optional[List[float]], part_info: Dict) -> float:
        sensors = part_info.get("sensor_locations", [])
        if not sensors or not part_bbox or len(part_bbox) < 4:
            return 0.0

        # Sensor locations are relative to PART bbox, not damage bbox
        pbx1, pby1, pbx2, pby2 = part_bbox
        pbw = pbx2 - pbx1
        pbh = pby2 - pby1

        # Damage center
        if not dmg_bbox or len(dmg_bbox) < 4:
            return 0.0
        cx = (dmg_bbox[0] + dmg_bbox[2]) / 2
        cy = (dmg_bbox[1] + dmg_bbox[3]) / 2

        min_dist = float("inf")
        for sensor in sensors:
            sx = sensor["offset_x_pct"] * pbw + pbx1
            sy = sensor["offset_y_pct"] * pbh + pby1
            dist = ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5
            min_dist = min(min_dist, dist)

        proximity_threshold = max(pbw, pbh) * 0.3
        if min_dist < proximity_threshold:
            return 1.0 - (min_dist / proximity_threshold)
        return 0.0

    def _classify_risk(self, probability: float) -> str:
        if probability < RISK_THRESHOLDS["low_max"]:
            return "LOW"
        elif probability < RISK_THRESHOLDS["moderate_max"]:
            return "MODERATE"
        elif probability < RISK_THRESHOLDS["high_max"]:
            return "HIGH"
        return "CRITICAL"

    def _get_possible_components(
        self, part_name: str, damage_type: str, internal_prob: float
    ) -> List[str]:
        if internal_prob < 0.2:
            return []

        part_key = self._normalize_part_name(part_name)
        part_info = PART_KNOWLEDGE.get(part_key, {})
        components = part_info.get("internal_components", [])

        if internal_prob < 0.4:
            return components[:2]
        elif internal_prob < 0.7:
            return components[:4]
        return components

    def _compute_uncertainty(self, measurement: Measurement) -> Dict[str, float]:
        """Uncertainty summary for one measurement.

        ``overall`` is the 95 % half-width relative to the measurement itself
        — how much of the reported number is not actually known. It weights the
        risk aggregation, so a shaky measurement contributes less than a solid
        one, and it is reported verbatim to the frontend.
        """
        coverage = min(
            1.0,
            measurement.num_pixels / (4.0 * max(Meas.MIN_ROI_PIXELS, 1)),
        )
        reference_coverage = min(
            1.0,
            measurement.num_reference_pixels
            / (4.0 * max(Meas.MIN_REFERENCE_PIXELS, 1)),
        )
        coverage_unc = 1.0 - (0.6 * coverage + 0.4 * reference_coverage)

        if measurement.sigma_total_mm is None or measurement.deformation_depth_mm in (None, 0):
            relative_unc = 1.0
        else:
            half = Unc.Z_95 * measurement.sigma_total_mm
            relative_unc = float(np.clip(half / max(measurement.deformation_depth_mm, 1e-6), 0.0, 1.0))

        fit_unc = 0.0 if measurement.num_reference_pixels >= Meas.MIN_REFERENCE_PIXELS else 0.3
        overall = float(np.clip(0.55 * relative_unc + 0.30 * coverage_unc + 0.15 * fit_unc, 0.0, 1.0))

        return {
            "measurement": round(relative_unc, 3),
            "coverage": round(coverage_unc, 3),
            "pixel_count": int(measurement.num_pixels),
            "reference_pixel_count": int(measurement.num_reference_pixels),
            "sigma_total_mm": measurement.sigma_total_mm,
            "overall": round(overall, 3),
        }

    def _aggregate_risk(self, analyses: List[DamageAnalysis]) -> float:
        if not analyses:
            return 0.0

        probs = [a.internal_damage_probability for a in analyses]
        weights = [a.confidence * (1.0 - a.uncertainty_score) for a in analyses]

        total_weight = sum(weights)
        if total_weight == 0:
            return max(probs)

        weighted_avg = sum(p * w for p, w in zip(probs, weights)) / total_weight
        max_prob = max(probs)

        return round(weighted_avg * 0.6 + max_prob * 0.4, 3)

    @staticmethod
    def _img_to_b64(img: np.ndarray, quality: int = 85) -> str:
        """Encode a BGR numpy image as a base64 JPEG string."""
        try:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                return base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            pass
        return ""

    def _generate_visualizations_b64(
        self,
        image: np.ndarray,
        depth_map: np.ndarray,
        analyses: List[DamageAnalysis],
        session_id: str,
    ) -> Dict[str, str]:
        """Generate depth visualizations, save to disk, and return as base64 strings."""
        out: Dict[str, str] = {}
        try:
            M5_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            # One colour range for every depth-derived image, so the depth map
            # and the contour map agree with each other (see
            # _depth_color_range for why this is the near field and not the
            # whole frame).
            lo, hi = self._depth_color_range(depth_map)

            # ── 1. Inferno depth map ───────────────────────────────────────────
            depth_vis = self._create_depth_visualization(depth_map, (lo, hi))
            depth_path = M5_OUTPUT_DIR / f"{session_id}_depth.png"
            cv2.imwrite(str(depth_path), depth_vis)
            out["depth_map_b64"] = self._img_to_b64(depth_vis)

            # ── 2. 50% blend overlay on original image ─────────────────────────
            if image is not None and depth_vis.shape[:2] == image.shape[:2]:
                overlay_50 = cv2.addWeighted(image, 0.5, depth_vis, 0.5, 0)
                out["depth_overlay_b64"] = self._img_to_b64(overlay_50)

                # 30% blend (subtle)
                overlay_30 = cv2.addWeighted(image, 0.7, depth_vis, 0.3, 0)
                out["depth_overlay_30_b64"] = self._img_to_b64(overlay_30)

                # Side-by-side: original | depth
                h, w = image.shape[:2]
                depth_resized = cv2.resize(depth_vis, (w, h))
                side_by_side = np.hstack([image, depth_resized])
                out["sidebyside_b64"] = self._img_to_b64(side_by_side)

            # ── 3. Risk overlay with damage bounding boxes ─────────────────────
            risk_overlay = self._create_risk_overlay(image, analyses)
            risk_path = M5_OUTPUT_DIR / f"{session_id}_risk.png"
            cv2.imwrite(str(risk_path), risk_overlay)
            out["depth_heatmap_annotated_b64"] = self._img_to_b64(risk_overlay)

            # ── 4. Depth contour map ───────────────────────────────────────────
            try:
                # Same range as the depth map above: two images of the same
                # data must not use two different colour scales.
                norm = np.clip((depth_map - lo) / max(hi - lo, 0.001), 0, 1)
                norm8 = (norm * 255).astype(np.uint8)
                contour_img = cv2.cvtColor(norm8, cv2.COLOR_GRAY2BGR)
                for level in range(10, 256, 25):
                    contours, _ = cv2.findContours(
                        (norm8 > level).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(contour_img, contours, -1, (0, 200, 255), 1)
                out["depth_contours_b64"] = self._img_to_b64(contour_img)
            except Exception:
                pass

        except Exception as e:
            logger.warning(f"[M5] Visualization generation failed: {e}")

        return out

    @staticmethod
    def _depth_color_range(depth_map: np.ndarray) -> Tuple[float, float]:
        """Colormap span for a depth image: the **near field**, not the frame.

        The frame's 5th-95th percentile spends almost the whole ramp on the
        background. Measured over the saved depth PNGs of the 99-image sweep
        (2026-10-02): the vehicle — which sits in the dark half of the image —
        occupied grey levels **0-34 of 255**, i.e. ~13 % of the colormap, 31
        distinct values, std 11. That is why a dent rendered as one flat colour
        wherever the photograph clearly shows a crushed panel: the damage's own
        depth variation was being squeezed into ~4-13 output levels.

        The near field (5th-50th percentile of metric Z) is where the subject
        vehicle sits, so it now receives the full ramp and everything beyond it
        saturates at the "far" end. Only *colour mapping* changes — the depth
        array itself, and every measurement taken from it, are untouched.

        Falls back to the 5th-95th percentile when the near half carries no
        usable range (a depth map that is nearly constant).

        Returns ``(lo, hi)`` in metres.
        """
        finite = depth_map[np.isfinite(depth_map)]
        if finite.size < 100:
            return 0.0, 1.0
        lo = float(np.percentile(finite, 5))
        hi = float(np.percentile(finite, 50))
        if not np.isfinite(hi - lo) or (hi - lo) < 1e-6:
            hi = float(np.percentile(finite, 95))
        if (hi - lo) < 1e-6:
            hi = lo + 1.0
        return lo, hi

    def _create_depth_visualization(
        self, depth_map: np.ndarray, color_range: Optional[Tuple[float, float]] = None
    ) -> np.ndarray:
        """Colourise metric depth with INFERNO over ``color_range``.

        ``color_range`` is ``(lo, hi)`` in metres from :meth:`_depth_color_range`;
        it defaults to that when omitted so a caller cannot silently reintroduce
        the whole-frame normalisation.
        """
        lo, hi = color_range if color_range is not None else self._depth_color_range(depth_map)
        normalized = np.clip((depth_map - lo) / max(hi - lo, 0.001), 0, 1)
        colored = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        return colored

    def _create_risk_overlay(
        self, image: np.ndarray, analyses: List[DamageAnalysis]
    ) -> np.ndarray:
        overlay = image.copy()
        for a in analyses:
            x1, y1, x2, y2 = [int(v) for v in a.bbox]
            color = (0, 255, 0) if a.risk_level == "LOW" else \
                    (0, 255, 255) if a.risk_level == "MODERATE" else \
                    (0, 128, 255) if a.risk_level == "HIGH" else (0, 0, 255)

            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"{a.part_name}: {a.internal_damage_probability:.0%}"
            cv2.putText(overlay, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return overlay

    def _analysis_to_dict(self, a: DamageAnalysis) -> Dict[str, Any]:
        """Serialise one analysis.

        ``depth_analysis.baseline_deviation_mm`` is now a real deformation in
        millimetres (it was previously metres × metres-per-pixel × 1000, which
        reported a visible dent as 0.11 mm), and ``measurement`` carries the
        interval and grade that must accompany it.
        """
        m = a.measurement
        lo, hi = (m.interval_mm if m is not None else (None, None))
        return {
            "damage_index": a.damage_index,
            "damage_type": a.damage_type,
            "part_name": a.part_name,
            "confidence": a.confidence,
            "bbox": [round(float(v), 1) for v in (a.bbox or [])],
            "polygon": a.polygon,
            "measurement_grade": a.measurement_grade,
            "depth_analysis": {
                # dimensionless, bounded, non-constant (plan section 8.4)
                "relative_depth": round(a.relative_depth, 4),
                # real units, with the interval that qualifies them
                "depth_range_mm": [
                    None if lo is None else round(lo, 2),
                    None if hi is None else round(hi, 2),
                ],
                "deformation_area_pct": round(a.deformation_area_pct, 3),
                "surface_deformation_score": a.surface_deformation_score,
                "baseline_deviation_mm": round(a.baseline_deviation_mm, 3),
                "local_curvature": round(a.local_curvature, 6),
                "published": bool(m is not None and m.measured),
            },
            "internal_damage_prediction": {
                "probability": round(a.internal_damage_probability, 3),
                "has_internal_damage": a.internal_damage_probability >= 0.50,
                "binary_label": "INTERNAL_DAMAGE" if a.internal_damage_probability >= 0.50 else "SURFACE_ONLY",
                "risk_level": a.risk_level,
                "reasoning_factors": a.reasoning_factors,
            },
            "possible_internal_components": a.possible_internal_components,
            "uncertainty": a.uncertainty,
            "warnings": list(m.warnings) if m is not None else [],
        }

    def _clear_gpu_cache(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _log_result(self, result: Dict[str, Any]):
        # One structured line per request (plan section 14, observability).
        logger.info(
            "[M5] method=%s source=%s grade=%s scale=%s measured=%s/%s "
            "max_mm=%s risk=%.1f time=%sms stages=%s",
            result.get("method"),
            result.get("depth_source"),
            result.get("measurement_grade"),
            result.get("scale_source"),
            result.get("num_damages_measured", 0),
            result.get("num_damages_analyzed", 0),
            result.get("max_deformation_depth_mm"),
            float(result.get("vehicle_level_internal_damage_risk", 0.0)) * 100,
            result.get("inference_time_ms", 0),
            result.get("stage_timings_ms"),
        )

    def is_available(self) -> bool:
        return self._metric_depth is not None and self._metric_depth.is_available()

    def get_info(self) -> Dict[str, Any]:
        """Health payload for /api/pipeline/health (plan section 14)."""
        ready = self.is_available()
        estimator = self._metric_depth
        info = {
            "module_id": self.MODULE_ID,
            "module_name": self.MODULE_NAME,
            "version": self.VERSION,
            "depth_model_ready": ready,
            "depth_model": getattr(estimator, "model_type", None) if ready else None,
            "device": getattr(estimator, "device", None) if ready else None,
            "metric_models": sorted(self.METRIC_MODELS),
            "last_depth_method": self.last_depth_method,
            "last_depth_source": self.last_depth_source,
            "last_scale_source": self.last_scale_source,
            "publishes_measurements": ready,
            "measurement_grades": list(M5Grade.ORDER),
        }
        if ready:
            try:
                import torch
                if torch.cuda.is_available() and str(getattr(estimator, "device", "")) == "cuda":
                    info["vram_allocated_mb"] = round(
                        torch.cuda.memory_allocated() / 1e6, 1
                    )
                    info["vram_reserved_mb"] = round(
                        torch.cuda.memory_reserved() / 1e6, 1
                    )
            except Exception:
                pass
        return info
