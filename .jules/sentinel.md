## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Hardcoded Secret
**Vulnerability:** The application was using a hardcoded default value for `JWT_SECRET_KEY` in `backend/app/config.py`.
**Learning:** Pydantic models should not have default values for sensitive configuration parameters like secret keys. This enforces the presence of the environment variable, causing an immediate crash on startup if missing, which is a safer default.
**Prevention:** Always declare sensitive parameters without defaults (e.g., `JWT_SECRET_KEY: str`) to prevent hardcoded secret vulnerabilities.
