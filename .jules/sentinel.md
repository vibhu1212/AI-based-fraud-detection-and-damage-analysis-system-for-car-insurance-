## 2026-07-18 - Path Traversal Vulnerability in modules.py
**Vulnerability:** The `get_sample_file` and `process_sample` endpoints accepted user-controlled `sample_name` inputs and directly concatenated them to a base path without enforcing directory boundaries, allowing LFI.
**Learning:** Constructing paths securely requires canonicalizing both the base and target paths (via `.resolve()`) and explicitly enforcing boundaries (via `.is_relative_to()`).
**Prevention:** Always use `.resolve()` and `.is_relative_to()` when constructing file paths from user inputs.
