# Local application smoke run — 2026-12-21

## Scope

Used the developer-only `datasets/QuickShare_2603162320` folder for local
verification. The 99 input images remain ignored/untracked and are not included
in Git or Git LFS. This is descriptive smoke evidence, not a labeled evaluation
or a claim of model accuracy or DPDP compliance.

## Environment and setup

- Linux x86_64, Python 3.12.3, 8 logical CPUs, NVIDIA RTX 3050 (6 GiB).
- Ran `python3 scripts/bootstrap.py --check-only`; required model checksums and
  diagnostics passed.
- The completed setup selected PyTorch `2.10.0+cu128`; diagnostics reported
  CUDA available on the RTX 3050.
- Backend `/health` and `/api/health` and frontend Vite root returned HTTP 200.
- Required model registry state was `local_ready`; all five required weights
  and the generated M4 compatibility alias were verified.

## Pipeline observations

- The first requests were rejected with the expected `busy` response while an
  earlier pipeline job held the admission slot. No competing job was forced.
- After the slot cleared, the first QuickShare image completed M0–M7 with HTTP
  200, no skipped modules, no failed modules, and no pipeline errors.
- Five consecutive images completed M0–M7, each with no skipped or failed
  modules. Wall times were 3.25–4.09 seconds on the local GPU setup.
- A headless Chrome render of the frontend confirmed the assessment desk
  rendered. The browser did not perform a file-selection/click-driven upload;
  the image requests were sent directly to the same `/api/pipeline/run`
  endpoint used by the frontend.

These timings are a small local smoke sample and are not a performance
benchmark. No image-derived details are included in this report.

## Regression checks

- Full backend suite: **203 passed, 19 skipped, 35 warnings**.
- Focused bootstrap, model registry, and module privacy tests: **14 passed**.
- Frontend ESLint and production build: passed.
- `git diff --check`: passed before commit.

## Remaining limits

- Browser automation does not yet drive image selection through report display.
- Dataset images are not labeled/adjudicated; no accuracy, precision, recall,
  F1, or mAP result can be inferred.
- The active GPU cache and M5 external model cache were already available;
  this run does not verify M5 cold-cache install or first download.
- The startup/UI/API changes still require post-commit CI.
