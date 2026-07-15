## 2025-07-15 - Hardcoded Path and LFI Vulnerability
**Vulnerability:** The endpoints `get_sample_file` and `process_sample` in `modules.py` used a hardcoded developer path and did not validate that the user-provided `sample_name` parameter stayed within the directory, leading to a Path Traversal / Local File Inclusion vulnerability.
**Learning:** Even internal or demo-focused endpoints can expose critical system files if user input is concatenated to file paths without path canonicalization (`.resolve()`) and directory bound checking (`.is_relative_to()`).
**Prevention:** Always use `pathlib.Path.resolve()` on user-constructed paths and explicitly enforce boundaries using `.is_relative_to(base_dir)`. Remove hardcoded local paths and use configuration variables instead.
