# M7 Audit and Improvements

Updated: 2026-12-08
Status: **Guardrails implemented; report is a draft, and upstream M6/M1/M5 validation remains incomplete**

## 1. Active implementation

The active report generator is `modules/m7_report/service.py`, exposed through a Windows-safe backend service adapter. It composes a structured JSON report, draws model overlays, and previously called OpenRouter when an API key was configured; template text is available as a fallback.

## 2. Findings

- The prior rules function could return `APPROVED` or `REJECTED` using uncalibrated M1 fraud scores, M0 `passed`, model severity, and unverified costs.
- Template output called model detections confirmed findings, repeated unverified costs, and said the value included severity markup.
- LLM prompts asked for “expert” conclusions from only partial structured outputs and did not explicitly prohibit invented hidden damage, fraud, repairability, or claim decisions. JSON parsing alone does not make an answer factual.
- M5's unvalidated internal heuristic was presented as risk in the report.
- M6 values lack per-item citations and are not settlement-ready; report code previously emitted them as total cost.
- The report omitted image-specific polygon evidence and did not clearly distinguish a model candidate from a surveyor-confirmed finding.

## 3. Changes implemented

- Every report decision is now `DRAFT_REQUIRES_HUMAN_REVIEW`; M7 no longer approves or rejects a claim from current module scores.
- Human approval and draft status are explicitly returned.
- OpenRouter generation is disabled even when a key is present, pending factuality, structured-output, privacy, and cross-module validation. The deterministic template is the default.
- Template language describes candidate regions/model-assigned categories and requires surveyor verification; it does not call them confirmed damage.
- M7 hides unverified costs/breakdowns unless `claim_settlement_ready` is explicitly true.
- M5 risk is represented as an uncalibrated priority index, not a probability or hidden-damage confirmation.
- The report includes M0 quality decision/warnings, M1 review indicators without a fraud probability, and available M3/M4 boxes/polygons as evidence.
- Recommendation level is always surveyor review; no “fast track eligible” outcome is produced.

## 4. Tests

Added M7 guardrail checks for high/low fraud-score non-decisions, suppression of unverified cost totals, M5 risk semantics, non-confirmatory template language, and disabled LLM behavior.

`backend/venv/bin/pytest -q backend/tests/test_m7_report_guardrails.py` → **4 passed**, one existing Requests dependency warning.

No real claim cases with adjudicated report ground truth were available. Hallucination rate, report completeness, and end-user readability are not measured.

## 5. Remaining work

- Add versioned typed report inputs and validate all numbers/labels against immutable source module outputs.
- Handle incomplete/failed upstream modules as unavailable; do not use default zeros or empty strings as findings.
- Add authorized redacted claim fixtures, independently reviewed by surveyors, for factuality and omission tests.
- Re-enable LLM only after schema validation, evidence traceability, injection tests, unsupported-claim checks, and repeatability/privacy/cost evaluation.
- Validate M7 with the corrected M6 route and after M1/M3/M4/M5 final contracts are reconciled.
