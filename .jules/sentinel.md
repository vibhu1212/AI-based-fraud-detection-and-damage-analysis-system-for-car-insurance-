## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2025-02-27 - Hardcoded JWT Secret Key
**Vulnerability:** The application's configuration file (`backend/app/config.py`) included a default hardcoded value for `JWT_SECRET_KEY` in its Pydantic `BaseSettings` definition.
**Learning:** Assigning a default value to sensitive configuration parameters like `JWT_SECRET_KEY` allows the application to start and run using that hardcoded secret if the corresponding environment variable is omitted. This can lead to severe security vulnerabilities, such as unauthorized access or token forgery, especially if the code is deployed without properly overriding the default.
**Prevention:** Never assign default values to sensitive configuration parameters in Pydantic settings. Declare them without defaults (e.g., `JWT_SECRET_KEY: str`) so the application will immediately fail to start if the required environment variable is missing, thus preventing accidental use of hardcoded secrets.
