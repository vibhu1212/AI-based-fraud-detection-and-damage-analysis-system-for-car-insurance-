## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.

## 2026-07-28 - Fix Path Traversal in Classification Endpoints
**Vulnerability:** Endpoints in classification_experiment.py constructed file paths directly from user input (tag) without canonicalization, leading to LFI.
**Learning:** FastAPIs Path operations must securely resolve and validate user inputs against a base directory to prevent directory traversal.
**Prevention:** Always use pathlib.Path.resolve() and .is_relative_to(base_dir) when constructing paths from user input.
