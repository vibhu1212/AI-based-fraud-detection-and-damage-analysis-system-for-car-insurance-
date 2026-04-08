
## 2024-05-18 - Path Traversal Vulnerability in Storage Service
**Vulnerability:** The StorageService failed to securely resolve and use file paths. Specifically, `upload_file` did not define `file_path`, and other methods used redundant, potentially bypassable path validation checks instead of canonicalizing paths.
**Learning:** Path traversal defenses must explicitly reject dangerous path components (absolute indicators, '..'), resolve the path canonically using `Path.resolve()`, ensure it falls within the expected base directory using `Path.is_relative_to()`, and consistently use this resolved `Path` object for all file system operations.
**Prevention:** Implement a single centralized `_get_safe_path` method that strictly follows this validation logic and return the resolved `Path` object, ensuring all file operations use this method rather than ad-hoc string manipulations.
