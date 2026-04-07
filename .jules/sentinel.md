
## 2024-04-07 - Implement strict canonical path traversal prevention
**Vulnerability:** The codebase had inconsistent, redundant implementations of path security validation, and one of the core functions `upload_file` referenced a file variable prior to assignment which caused application errors or bypasses in storage security due to weak manual path manipulation.
**Learning:** Checking for directory traversal by simply rejecting string patterns (`..`, `/`) is insufficient and prone to bypasses and duplicate code. Combining string validation with explicitly resolving the file path natively via `Path.resolve()` and asserting `is_relative_to(base_path)` guarantees safe evaluation against the underlying filesystem layout.
**Prevention:** Always use a single, thoroughly vetted, centralized internal method (e.g., `_get_safe_path`) that returns a fully resolved `Path` object verified with `is_relative_to` to enforce bounds before execution of file I/O operations.
