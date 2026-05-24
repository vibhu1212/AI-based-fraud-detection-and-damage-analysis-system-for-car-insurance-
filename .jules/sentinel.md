## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Command Injection via os.system
**Vulnerability:** The script `backend/scripts/download_tau_vehicle_classification.py` uses `os.system` with formatted strings, which exposes a command injection risk. If an attacker controls the `competition_name` or `download_dir` variables, they can inject arbitrary bash commands using `&` or `;`.
**Learning:** `os.system` runs commands via a subshell and evaluates all inputs as strings. Even variables thought to be internal could be overwritten via user input, exposing serious command injection flaws.
**Prevention:** Avoid `os.system`. Prefer `subprocess.run` passing arguments as a list to cleanly isolate the command execution from the command's arguments, and set `shell=False` (which is the default).
