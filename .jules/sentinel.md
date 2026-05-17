## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-17 - Hardcoded Sensitive Configuration Defaults
**Vulnerability:** The `JWT_SECRET_KEY` had a hardcoded default value (`"insurai-dev-secret-change-in-production"`) in the Pydantic `Settings` class. This allows the application to start with a known, insecure secret if the environment variable is missing, leading to severe JWT forgery vulnerabilities.
**Learning:** In Pydantic `BaseSettings`, assigning a default string to a sensitive parameter makes the field optional in practice, bypassing environment variable enforcement.
**Prevention:** Never assign default values to sensitive configuration parameters (e.g., secret keys, API tokens). Declare them without defaults (e.g., `JWT_SECRET_KEY: str`) so the application immediately crashes on startup if the required environment variable is missing.
