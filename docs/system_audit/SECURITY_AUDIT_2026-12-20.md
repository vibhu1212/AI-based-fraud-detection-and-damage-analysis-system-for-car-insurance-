# Security and Portability Audit — 2026-12-20

## Credential findings

- A root `kaggle.json` containing non-empty Kaggle username/key fields was tracked in Git history and was removed from the current tree in `bc37254`. `/kaggle.json` is now ignored; the developer's local copy is ignored and remains local. Treat the historical credential as exposed and revoke/rotate it in Kaggle. No credential values are recorded here.
- A pre-existing, untracked local `.sisyphus/handoff.md` contains OpenRouter and Roboflow credential strings. The note was not added or pushed; the `.sisyphus/` directory is now ignored by `6d5bc14`. Since the credentials were present in the shared workspace, revoke/rotate them at their providers. No values are recorded here.
- `backend/.env` is absent from the current Git index, but `git log --all -- backend/.env` finds three historical revisions.
- A value in historical commit `dff665b2f1c4` matches the OpenRouter API key format. Treat it as an exposed credential even though no value was printed during the audit. Revoke/rotate it in the OpenRouter account and review usage.
- GitHub secret scanning currently reports one open OpenRouter API-key alert for this repository. The alert metadata was checked without retrieving or printing the token value; rotation and alert resolution remain pending.
- The local, ignored `backend/.env` exists and contains a custom-looking OpenRouter value. Its value was not printed or copied into this report. Confirm it is rotated and replace it with a new key only if the application still needs that integration.
- Historical `.env` checks found no value matching the OpenAI key format or AWS access-key format. This was a targeted format check of `backend/.env`, not a comprehensive secret scan of every Git blob.
- The known development JWT secret was present in historical `.env` revisions; it is a default/dev value, not evidence of a unique production credential. Production startup already rejects that value according to the existing audit record.
- Do not rewrite history until the repository owner approves a coordinated operation. Index removal alone does not remove historical objects.

## Portability findings and changes

- Removed hardcoded `/home/kartikay/...` paths from `backend/scripts/prepare_m3_datasets.py` and the M5 research benchmark scripts.
- M3 dataset archives now default to repository-root filenames and support `M3_SURVEYOR_ZIP` and `M3_GOOGLE_ZIP` overrides. The source archives remain external research inputs; none were bundled.
- M5 benchmark backend discovery now uses a path derived from `__file__` and fails clearly if the repository layout is not found.
- Remaining scan scope: the source/config/docs roots were searched for common Linux/macOS/Windows home paths, excluding Git data, generated results, binaries, and M4 research. No matches remained in that scope after the changes.

## Verification and limitations

- Historical env scan reported commit IDs, variable names, and format-match booleans only; secret values were not displayed.
- Modified Python scripts passed `py_compile`.
- No provider account was accessed, and no token was revoked or rotated by this audit.
- GitHub secret-scanning alert metadata was queried using fields that exclude secret material; one OpenRouter alert remains open.
- The Kaggle finding was established by a targeted check of the tracked root file; values were not emitted. `bc37254` removes the file from the current tree only. No Git history rewrite was performed.
- This is not a complete enterprise secret scan. No `gitleaks`, `trufflehog`, or `detect-secrets` executable was available. Broad scans across all historical blobs and every binary/document remain unverified.
