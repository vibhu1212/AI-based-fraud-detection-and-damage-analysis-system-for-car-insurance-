## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.

## 2026-07-29 - Path Traversal in File Serving Endpoints
**Vulnerability:** The classification experiment endpoints (`/confusion/{tag}`, `/report/{tag}`, `/per_class/{tag}`) directly appended user-provided tags to a file path without validating if the resolved path was within the intended directory. This allowed a Local File Inclusion (LFI) and path traversal vulnerability where an attacker could pass a tag like `../../../../etc/passwd` to read arbitrary system files.
**Learning:** Even internal or experimental APIs that serve dynamically generated files based on user input are susceptible to path traversal. String interpolation (`f"confusion_matrix_{tag}.png"`) is not a defense against `../` characters when constructing paths.
**Prevention:** Always canonicalize user-influenced file paths by resolving them and verifying they are relative to the expected base directory (e.g., using `path.resolve().is_relative_to(base_dir.resolve())`) before accessing the file system.
