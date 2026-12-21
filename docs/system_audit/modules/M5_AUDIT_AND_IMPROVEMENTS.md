# M5 Audit and Improvements

Updated: 2026-12-08
Status: **Partial; measurement output has guards, but metric accuracy and internal-risk model are not validated**

## 1. Active architecture

The active path is `modules/m5_depth/depth_estimator.py`, with ROI creation in `roi.py`, geometry in `metric_volume_engine.py`, uncertainty/grading in `features.py`, and response construction in `schema.py`. Windows-safe adapters under `backend/app/services/` expose these modules using `runtime_service_adapters.json`. The active metric-depth loader is in `modules/m5_depth/service.py`; that file was already modified by concurrent work and was not edited.

Flow: M4 damage ROI + M3 part polygon → local reference ring → depth source → reference-surface fit and geometric residual → uncertainty/grade → response. Current implementation explicitly distinguishes `metric`, `relative`, `heuristic`, and `unavailable` sources.

## 2. Scientific review

Apple Depth Pro is a monocular metric-depth foundation model with focal-length prediction ([Apple research summary](https://machinelearning.apple.com/research/depth-pro), [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/bc8b2058fd96978a4146f18298cb2d39-Paper-Conference.pdf)). That supports a metric camera-distance estimate in its intended setting; it does **not** establish millimetric dent-measurement accuracy on reflective automotive panels. A depth map is camera-to-surface distance, while dent depth requires a valid undamaged reference surface, correct mask alignment, suitable viewpoint, and propagated model/fit uncertainty.

The code contains useful safeguards: fallback perspective depth is explicitly tagged heuristic; nonmetric depth is qualitative; publication requires metric source and a configured uncertainty model; ring fit, noise, minimum area/reference pixels, and physical ceilings are checked. The local test suite constructs synthetic depth maps with known geometry and checks unit correctness, noise rejection, and implausible fits. Those are algorithmic tests, not real-car measurement validation.

Known scale fallbacks include nominal vehicle width, assumed focal length, and nominal vehicle frame fraction. These may support rough area/volume estimates only when the response carries their source/grade; they cannot support a precise insurance measurement. The current `SIGMA_LOCAL_M` / `SIGMA_ABS_M` values are configuration assumptions unless substantiated by an evaluation set with calibrated depth ground truth. No such real automotive depth/indentation ground truth was identified in this pass.

The hidden-component risk values are deterministic weighted heuristics from damage, part, severity, area, and geometry priors. No inspection-ground-truth validation was found. They were serialized as `probability`, `INTERNAL_DAMAGE`/`SURFACE_ONLY`, and a binary classifier result; these names overstated what is measured.

## 3. Changes implemented

In `modules/m5_depth/schema.py`, response construction now:

- labels internal risk as `uncalibrated_heuristic_priority_index_not_probability`;
- sets `internal_damage_probability_calibrated: false` and `internal_damage_assessment: review_indicator_only`;
- emits per-analysis `risk_index` and `manual_review_recommended` semantics instead of exposing a probability/binary decision;
- sets `has_internal_damage_detected` to `null` and top-level classification to `REVIEW_REQUIRED` with no threshold/confidence.

In `frontend/src/components/M5PipelineSection.tsx`, the M5 panel now presents an index and review-priority label, not a percent or “internal damage detected/no damage” assertion. It tells users that only physical inspection can confirm hidden damage. The geometry measurement UI continues to require a grade and 95% interval.

M5 module test `backend/tests/test_m5_risk_semantics.py` verifies the semantic downgrade and that the response builder does not mutate upstream values.

## 4. Verification

- M5 regression suite (measurement, ROI, visualization, risk semantics): **55 passed** in 2.21 s.
- Frontend `npm run build`: passed (TypeScript + Vite).
- Frontend `npm run lint`: passed.
- These checks validate contracts and rendering build, not physical measurement accuracy.

## 5. Critical integration issue

`modules/m6_cost/service.py` currently applies +10% / +25% hidden-damage markups using M5's `vehicle_level_internal_damage_risk` and also adds per-high-risk damage costs. Because M5's score is not validated as a probability or expected-loss estimator, this can change a claim estimate without supporting inspection evidence. M6 must stop applying this heuristic as a monetary markup (or use it only to request physical review) before the system is safe for valuation. This is queued for the M6 phase.

## 6. Remaining validation and limits

- Obtain real capture setup and reference data: calibrated stereo/structured-light/laser scan or instrumented dents with known baseline panel shape, scale, camera metadata, and held-out vehicles.
- Evaluate depth-map accuracy and focal length separately from dent residual depth; report MAE/RMSE/AbsRel only against valid ground truth.
- Validate local-surface fitting and interval coverage on curved panels, reflective paint, oblique views, damaged references, partial occlusion, and thin scratches.
- Measure prediction-interval coverage and calibration, not just synthetic fit accuracy.
- Validate sensor/component priors and hidden-risk categories against physical teardown/surveyor inspection; until then, M5 can recommend inspection but cannot claim internal damage.
- M5 `service.py` was dirty before this audit and remains untouched; verify any concurrent model-loading changes and do not start network downloads without a demonstrated requirement.

M5 is **not declared complete**: this audit made the output safer and retained validated software invariants, but no real physical measurement or internal-damage ground truth is available.
