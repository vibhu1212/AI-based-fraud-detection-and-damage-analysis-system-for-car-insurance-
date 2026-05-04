## 2025-02-14 - Overly Permissive CORS with Credentials
**Vulnerability:** The FastAPI application used `allow_origin_regex=".*"` alongside `allow_credentials=True` in `CORSMiddleware`.
**Learning:** This combination allows any origin to send authenticated requests (e.g., using cookies or authorization headers), entirely bypassing the intended origin whitelist in `settings.CORS_ORIGINS` and leaving the application vulnerable to Cross-Site Request Forgery (CSRF) or unauthorized cross-origin access.
**Prevention:** Never use wildcard regex like `.*` for `allow_origin_regex` when `allow_credentials=True`. Rely exclusively on a strict whitelist in `allow_origins`.
