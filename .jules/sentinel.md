## 2024-05-18 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` alongside `allow_credentials=True`, overriding the explicitly configured origin whitelist (`CORS_ORIGINS`).
**Learning:** This is a critical vulnerability that allows any origin to make authenticated requests, completely bypassing CORS protections meant to prevent unauthorized cross-origin access.
**Prevention:** Never use catch-all regex like `.*` for allowed origins when `allow_credentials` is `True`. Always rely on an explicit whitelist of allowed origins (e.g., from environment settings).
