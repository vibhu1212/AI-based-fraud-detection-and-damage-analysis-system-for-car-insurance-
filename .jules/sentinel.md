## 2024-04-18 - Overly Permissive CORS Configuration
**Vulnerability:** The `CORSMiddleware` in `backend/app/main.py` was configured with `allow_origin_regex=".*"` alongside `allow_credentials=True`.
**Learning:** This combination allows any origin to make authenticated requests, overriding the explicit `allow_origins` whitelist and creating a critical Cross-Origin Resource Sharing (CORS) vulnerability.
**Prevention:** Never use `allow_origin_regex=".*"` with `allow_credentials=True`. Always rely on a strict whitelist of allowed origins defined in the configuration.
