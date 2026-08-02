## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.

## 2026-08-02 - Add Input Canonicalization to File Endpoints
**Vulnerability:** Endpoints serving files based on user-provided tags lacked canonicalization, potentially exposing sensitive files on the host filesystem.
**Learning:** Always canonicalize user-provided path components by resolving both the target path and the base directory (e.g., path.resolve().is_relative_to(base_dir.resolve())) before enforcing boundaries.
**Prevention:** Apply strict canonicalization and boundary checks to all endpoints that construct file paths from user inputs.
