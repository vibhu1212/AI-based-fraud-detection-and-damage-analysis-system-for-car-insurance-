## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Missing Autoescape in Jinja2 PDF Generation
**Vulnerability:** The Jinja2 `Environment` used for generating PDF reports from HTML was missing the `autoescape` configuration. This allowed for Cross-Site Scripting (XSS) and Server-Side Template Injection (SSTI) vulnerabilities if user input was injected into the PDF templates.
**Learning:** Jinja2 `Environment` does not autoescape HTML by default when created directly without a framework like Flask. This allows raw HTML/JS to be interpreted.
**Prevention:** Always explicitly set `autoescape=select_autoescape(['html', 'xml'])` when initializing a Jinja2 `Environment` to ensure all user inputs are properly escaped.
