## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.

## 2026-07-31 - Fix Path Traversal in API Endpoints
**Vulnerability:** The classification experiment API endpoints constructed file paths using user-provided tags without canonicalization, allowing directory traversal to read arbitrary files.
**Learning:** Constructing `pathlib.Path` objects with user input is not inherently safe until resolved. Always canonicalize and validate against a base directory.
**Prevention:** Apply `.resolve().is_relative_to(base_dir.resolve())` to all file paths constructed from user input before accessing them.
