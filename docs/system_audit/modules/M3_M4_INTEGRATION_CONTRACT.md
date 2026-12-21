# M3/M4 Integration Contract (Read-Only Audit)

Updated: 2026-12-08
Scope: integration compatibility only. M3/M4 implementation, labels, checkpoints, and configs are protected and were not modified.

## Current observed contracts

- Both modules consume an OpenCV BGR NumPy image in original pixel coordinates.
- M3 `segment(image)` returns `{parts, model_used, total_parts_detected, inference_time_ms}`. Part records expose `name`, `bounding_box: [x1,y1,x2,y2]`, `confidence`, `mask_path`, and `polygon` (nested contour points in image pixels). Its implementation can also use heuristic fallback; `model_used` must be retained.
- M4 `analyze(image, parts=...)` returns `{damages, severity, total_damages, model_used, inference_time_ms, damage_class_counts, confidence_threshold}`. Damage records expose `damage_type`, `damage_class`, `raw_damage_class`, `confidence`, `bounding_box`, `polygon`, `mask_area_px`, `severity_score`, and `part_name`.
- The active M4 model line is six classes including `surface-damage`; mapping and checkpoint must be versioned together. Historical seven-class expectations in baseline tests are stale and must not be restored by changing M4.
- Pipeline schemas currently use `PartInfo.bounding_box` and `DamageInfo.bounding_box` in pixel XYXY form, but do not carry full polygon arrays as typed fields. The orchestrator currently passes M3 `parts` directly to M4 and copies M4 damage/severity dictionaries into result fields.

## Integration risks to resolve outside M3/M4

1. Make coordinate convention explicit in schemas/adapters: source image width/height, pixel origin, XYXY bounds, polygon point order, and clipping policy.
2. Preserve provenance fields (`model_used`, `raw_damage_class`, confidence, checkpoint id) through API/frontend/report consumers.
3. Do not treat all polygons as model masks. M3 may produce box-shaped fallback geometry; M4's detection fallback synthesizes a refined shape from the box. The integration layer must expose whether geometry is native segmentation, contour fallback, or heuristic. A shape that is visually smooth is not evidence of a measured mask.
4. Do not infer part assignment from overlap alone without confidence/uncertainty and spatial coordinate checks.
5. Existing typed schemas omit polygon coordinates and mask provenance; compatibility adapters should add optional versioned geometry fields without altering protected services.
6. M2 can now return `UNKNOWN`; orchestrator handling must prevent unsupported/unavailable vehicle types from becoming `CAR` or entering incompatible downstream stages.

## Validation status

This is a source-level contract inventory, not a model quality validation. M3/M4 checkpoints, metrics, classes, and outputs were not changed. Integration validation should run after M2/orchestrator ownership is reconciled and should include synthetic coordinate fixtures plus real images, while preserving M3/M4 code and artifacts.
