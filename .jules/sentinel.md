## 2026-07-04 - Path Traversal in Module API
**Vulnerability:** Path traversal (LFI) in API endpoints taking unvalidated file names from path/query parameters, allowing arbitrary file reads.
**Learning:** Constructing file paths by directly concatenating user input (like `sample_name`) with a base directory using `/` in `pathlib.Path` does not inherently prevent path traversal if the user input contains `../`.
**Prevention:** Always canonicalize paths using `.resolve()` and explicitly verify the resulting path remains within the intended base directory using `.is_relative_to(base_dir)`.
