# DPDP Privacy Readiness and M0 Data Flow — 2026-12-20

## Decision

**The repository is not certified or represented as DPDP compliant.** This work removes misleading compliance language and adds privacy-oriented safeguards, but software changes alone cannot establish lawful processing. The institution must identify the Data Fiduciary and processors, approve purposes and lawful basis, supply the required notice and grievance contact, set retention/deletion rules, and validate operational security before live personal data is processed.

The Digital Personal Data Protection Act, 2023 and the Digital Personal Data Protection Rules, 2025 have phased commencement. The 13 November 2025 commencement notification schedules sections 3–17 and related provisions 18 months after publication (13 May 2027), while specified institutional provisions took effect on publication. Rules 1, 2 and 17–21 took effect on publication; Rule 4 has a one-year timeline; Rules 3, 5–16, 22 and 23 have an 18-month timeline. Confirm the current notifications and applicable obligations with TIH-IoT/IIT Bombay counsel before deployment. Sources: [India Code — DPDP Act, including commencement footnote](https://www.indiacode.nic.in/bitstream/123456789/22037/1/a2023-22.pdf), [MeitY — DPDP Rules 2025, G.S.R. 846(E)](https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf), [MeitY — commencement notification G.S.R. 843(E)](https://www.meity.gov.in/static/uploads/2025/11/c56ceae6c383460ca69577428d36828b.pdf).

## Data flow found in source

| Path | Current behavior | Privacy consequence |
|---|---|---|
| Development pipeline `POST /api/pipeline/run` | Available only when backend debug mode is enabled. Reads image bytes for in-memory M0–M7 processing and returns results. The browser retains its preview and results in UI state. The endpoint does not persist the uploaded input. | Images can contain faces, vehicle registration marks, and EXIF fields such as capture time/location. User-supplied filenames are no longer logged or echoed; responses use `image_N`. |
| Claim photo and local storage | Authenticated customer can upload an original image to configured storage. The route now reads at most one byte above its 10 MB limit, validates actual JPEG/PNG format and a 40 MP dimension cap, then saves metadata, dimensions, size and SHA-256. File reads now check claim ownership for customers; surveyors/admins retain staff access. Original image is not automatically redacted before storage. | Durable personal data remains until the claim deletion path or an administrator removes it. No retention scheduler, backup expiry, or institution-approved retention schedule was found. |
| M0 redaction | Face and plate checkpoints are used when available; PaddleOCR is optional and a confidence/character-structure fallback exists. Redaction metadata now exposes detector availability and explicitly states coverage is unvalidated. Detected PII is blurred even when overlapping damage. | False negatives remain possible. Missing detectors yield `incomplete_missing_detector`; model availability is not evidence of complete redaction. Do not use this output as a privacy assurance or share it without inspection. |
| M1 | Reads original image bytes and inspects EXIF in memory for review indicators. The API now returns presence indicators rather than raw EXIF tag values. | The original claim image may still retain EXIF in storage. No calibrated fraud conclusion is produced. Retention and access policy still needs institutional definition. |
| M7 | The active report service is template-only with its LLM path disabled. | No image is sent to the LLM provider through the active report path. Recheck this before enabling any external model/service. |

## Implemented safeguards

- Removed the frontend statement “DPDP Act compliant.” The UI now says that redaction coverage is unvalidated and requires inspection.
- Removed damage-overlap suppression: detected faces and validated plate regions are blurred even when the box overlaps damage. This may obscure damage details in redacted downstream views; preserve originals only under the approved claim purpose/access/retention policy.
- M0 outputs per-detector availability, an incomplete/unvalidated status, and `pii_redaction_coverage_verified: false`.
- The development upload UI explains the local processing path, potential face/plate/EXIF content, in-memory browser state, and redaction limits. Analysis requires an acknowledgement that the submitter is authorized and understands redaction is not guaranteed.
- Development pipeline logs/responses no longer contain user-supplied filenames. Persistent storage object keys now use random identifiers instead of source filenames.
- The debug module-test upload endpoint now uses generated labels and omits client filenames from responses and logs; bundled sample processing also returns a generic label.
- Module-test responses now declare whether execution is module-only or includes upstream dependencies, making M4/M5/M7 runtime scope explicit.
- M0 PaddleOCR initialization now respects host-configured home and cache variables instead of overwriting process-wide settings with Linux-only temporary paths.
- M1 returns derived EXIF presence indicators rather than raw tag values such as timestamps, camera identifiers, and maker notes; software-tag anomaly text no longer echoes the source value. Its score remains an uncalibrated manual-review index.
- Persistent claim-photo upload now enforces a bounded read, matching declared and actual JPEG/PNG format, and a 40 MP limit before storage. This does not define a retention period or remove EXIF from evidence originals.
- Local storage downloads now verify claim existence and enforce customer ownership (with surveyor/admin access) before serving a media object.
- Added regression coverage for overlap masking, missing-detector status, filename minimization and upload route behavior.

## Blocking institutional work

1. Identify the legal Data Fiduciary, processors, contact and grievance channel. Replace the development acknowledgement with an institution-approved notice that itemizes personal data, purposes, rights and means to exercise them.
2. Approve the lawful basis/purpose for claim-photo processing and determine whether the insurer, TIH-IoT, IIT Bombay or another entity acts as Data Fiduciary/processor in each deployment.
3. Define retention periods for originals, redacted images, reports, audit records, backups and model/evaluation evidence; implement scheduled expiry and verify backup deletion.
4. Decide whether M1 requires original EXIF. Minimize/remove unnecessary metadata from derivative copies and restrict original access. Avoid logging image content, EXIF values, user filenames or storage credentials.
5. Complete a representative labeled face/plate privacy evaluation: recall, miss rate by angle/lighting/occlusion/vehicle type, and false positives. Until then, human inspection is mandatory and M0 redaction is not a compliance control.
6. Verify encryption at rest/in transit, storage permissions, key management, role access, audit trail, incident response/breach notification, vendor terms, and production configuration on the institution’s chosen infrastructure.
7. Validate accessibility and notice/consent handling for the actual user population and determine whether child or other special processing scenarios can occur.

## Verification

- `backend/venv/bin/python -m pytest -q tests/test_m0_pii_metadata.py tests/test_storage_privacy.py tests/test_pipeline_api_route.py` from `backend/`: **11 passed, 1 existing warning**.
- Full backend suite from `backend/`: **218 passed, 34 warnings**.
- `npm run lint && npm run build` from `frontend/`: passed.
- A source search of active README/frontend/backend/M0/audit documentation found no remaining DPDP compliance claim.
- This is an engineering readiness review, not a legal opinion, conformity assessment, or proof of privacy performance.
