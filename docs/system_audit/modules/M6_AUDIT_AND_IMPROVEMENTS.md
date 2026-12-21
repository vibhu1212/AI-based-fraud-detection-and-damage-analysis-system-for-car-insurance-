# M6 Audit and Improvements

Updated: 2026-12-08
Status: **Unsafe generic estimates disabled; accurate market-price estimation remains blocked by missing evidence**

## 1. Intended functionality and active paths

M6 turns confirmed repair scope into an itemized INR repair estimate and, only with verified policy terms, a settlement calculation. The repository had multiple paths:

- `CostEstimatorV3` in `modules/m6_cost/service.py`, called by the claim orchestrator.
- `EnhancedCostEstimator.estimate_damage_cost`, used by `/icve/estimate-preview`.
- A legacy ICVE Celery task and helpers in `backend/app/tasks/icve_calculation_v2.py`.
- A module-test `/M6` route in `backend/app/api/modules.py`.
- A frontend renderer in `modules/m6_icve_pricing/frontend/M6CostRenderer.tsx`.

The configured generic table and V3 constants have no current per-line quote source, exact vehicle variant, region/workshop provenance, repair-versus-replace scope, or invoice benchmark. No human-reviewed repair invoices, workshop estimates, or surveyor valuation corpus were found. Therefore, prior price error and accuracy cannot be measured from this repository.

## 2. Verified root causes of off estimates

- Generic damage/severity costs and multipliers were used as if they were vehicle-specific repair prices.
- Detector confidence changed monetary value even though it measures model uncertainty, not repair cost.
- M4 severity and M5 heuristic hidden-damage risk added unsupported percentage markups.
- Missing damage labels and vehicle classes fell back to dent/car/Swift-style assumptions.
- Legacy fallback paths could produce a number after lookup failure; exception and skipped-module outputs could also appear as zero cost.
- Age-only depreciation was applied without policy terms, part category/material, or eligibility basis.
- Tax assumptions were global rather than taken from a classified quote line.
- Duplicate detections/repair scopes lacked a verified adjudication and line-item deduplication basis.

## 3. Changes made

- `CostEstimatorV3` now returns evidence metadata and `total_cost: null` for damage findings. It does not apply generic table values, confidence discounts, severity markups, M5 markups, or default prices.
- The legacy `estimate_damage_cost` path now returns `unavailable`; its `to_dict()` omits zero-valued breakdowns that could be mistaken for real amounts. `/icve/estimate-preview` consequently returns an unavailable response rather than a generic price.
- The image-only `/M6` module endpoint remains unavailable because an image does not establish vehicle variant, confirmed repair scope, quote, region, or policy terms.
- Orchestrator error and skipped states now carry `total_cost: null`, `adjusted_total: null`, and an explicit unavailable reason instead of zero.
- Legacy vehicle extraction no longer substitutes Maruti Swift, default year/brand/model, and unknown damage labels no longer map to dent.
- The legacy ICVE task is non-mutating and cannot satisfy the ICVE P0 lock.
- Added `modules/m6_cost/quote_engine.py` for Decimal arithmetic over caller-supplied quote lines. It validates required fields, duplicate IDs, quantities, amounts, tax bounds, dates, and expiry. It explicitly labels quote provenance as caller supplied and not independently verified; it never applies policy deductions or marks a claim settlement ready.
- The M6 renderer shows no verified valuation unless the backend explicitly marks it settlement-ready. Current image-only flow never does so.
- Claim valuation reads are scoped to the claimant, assigned surveyor, or administrator.

## 4. Verification

Focused tests cover quote arithmetic, fractional labour quantity, expired/future quotes, duplicate IDs, invalid tax, absent quote provenance, non-mutating legacy task behavior, access control, unknown mappings, generic estimate suppression, and pipeline failure semantics.

The quote arithmetic is not price-accuracy evidence. No MAE, MAPE, or estimate-range coverage can be reported until actual reference invoices/assessments are supplied and adjudicated.

## 5. Data required to estimate prices accurately

For each repair event, collect a privacy-reviewed and human-adjudicated record with:

- Exact make/model/variant/year and market/region.
- Workshop/provider identity, quote/invoice date, and document reference.
- Part identifier, OEM/aftermarket status, repair or replacement action, quantity, unit price, tax classification/rate, labour hours/rate, paint/material and other line items.
- Surveyor-confirmed damaged component and repair scope, linked to images without treating detector confidence as cost.
- Policy wording, deductible, add-ons, depreciation basis, exclusions, and actual approved payable amount kept separate from gross repair cost.
- Duplicate/overlap resolution for multiple detections referring to the same repair operation.

Split training/validation/test by vehicle claim and preferably workshop/time to prevent repeated catalogue pricing from leaking. Report gross repair estimate and policy settlement as separate targets. Use MAE and median absolute percentage error on held-out claims, plus error by vehicle/part/region, under/over-estimation rates, and interval coverage for any estimate range. Do not tune on the test set.

Until this evidence is available, the correct system behavior is to request a verified quote and surveyor confirmation, not fabricate a near-market amount.

## 6. Remaining limitations and acceptance gate

M6 is **not production-ready for automatic monetary estimation or settlement**. The current work prevents unsupported totals from being shown as facts and provides safe arithmetic for caller-supplied quote lines. It does not verify quote authenticity or determine whether repair/replacement, coverage, tax, depreciation, or settlement is correct. These require document/source verification, applicable policy rules, and a held-out benchmark. No real-world pricing accuracy claim is made.

References informing the market-data caveat: [Nexa service-cost calculator](https://www.nexaexperience.com/service/service-cost-summary) describes indicative cost lookup dependent on vehicle/service inputs; [Insurance Institute of India study material](https://www.insuranceinstituteofindia.com/documents/d/guest/ic-38-ia-eng-non-life) describes surveyor assessment in claim handling. Applicable tax and policy treatment must be taken from the actual line item and policy, not a blanket M6 multiplier.
