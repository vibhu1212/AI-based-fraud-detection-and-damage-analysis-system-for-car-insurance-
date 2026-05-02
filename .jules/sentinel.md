## 2024-05-18 - [Overly Permissive CORS Configuration]
**Vulnerability:** The FastAPI application used `allow_origin_regex=".*"` alongside `allow_credentials=True` in its CORS configuration.
**Learning:** Using a wildcard regex alongside credentials enables any malicious site to perform cross-origin requests using the authenticated user's credentials, completely bypassing the CORS protections intended by the `settings.CORS_ORIGINS` whitelist.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when configuring CORS with credentials. Never use wildcard domains or wildcard regexes.
