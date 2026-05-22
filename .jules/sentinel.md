## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2026-05-22 - Hardcoded Default JWT Secret Key
**Vulnerability:** The `JWT_SECRET_KEY` in `backend/app/config.py` had a default hardcoded value. This is a critical security risk as it could lead to the exposure of the secret key in production if the environment variable is not explicitly set, allowing attackers to forge JWT tokens and bypass authentication.
**Learning:** In Pydantic `BaseSettings`, assigning a default value to sensitive configuration parameters like secret keys or API tokens can cause the application to run with an insecure default instead of failing fast if the required environment variable is missing.
**Prevention:** Never assign default values to sensitive configuration parameters in Pydantic settings. Declare them without defaults (e.g., `JWT_SECRET_KEY: str`) so the application immediately crashes on startup if the required environment variable is missing.
