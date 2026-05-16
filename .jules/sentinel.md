## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Jinja2 Template Autoescaping Disabled
**Vulnerability:** The Jinja2 `Environment` used for PDF generation was instantiated without the `autoescape` parameter. This defaults to `False`, allowing unescaped user input in templates, which can lead to Cross-Site Scripting (XSS) if viewed in a browser or Server-Side Template Injection (SSTI).
**Learning:** Jinja2 environments do not enable HTML/XML autoescaping by default. Failing to enable it explicitly leaves applications vulnerable when rendering user-controlled data into templates.
**Prevention:** Always explicitly set `autoescape=select_autoescape(['html', 'xml'])` when configuring a Jinja2 `Environment`.
