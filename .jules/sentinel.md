## 2024-05-24 - Path Traversal in Test Modules API
**Vulnerability:** The API endpoints `get_sample_file` and `process_sample` took an unsanitized `sample_name` parameter and concatenated it with a hardcoded `sample_dir` using `pathlib`. An attacker could pass `../` components to escape the base directory and read arbitrary files on the system.
**Learning:** `pathlib`'s `/` operator does not automatically sanitize or prevent path traversal when the right-hand side contains `../` or absolute paths.
**Prevention:** Always validate user-provided path components by resolving the final path using `.resolve()` and checking if it remains relative to the intended base directory using `.is_relative_to(base_dir)`, or strictly enforce that the input cannot contain `/`, `\`, or `..`.
