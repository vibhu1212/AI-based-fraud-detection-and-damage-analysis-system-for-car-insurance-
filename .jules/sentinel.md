## 2024-05-24 - Overly Permissive CORS Configuration
**Vulnerability:** The FastAPI `CORSMiddleware` was configured with `allow_origin_regex=".*"` and `allow_credentials=True`. This overrides the `allow_origins` whitelist and allows any origin to make authenticated cross-origin requests, leading to potential CSRF-like vulnerabilities or data leakage to malicious sites.
**Learning:** In FastAPI, setting `allow_origin_regex=".*"` alongside `allow_credentials=True` completely bypasses CORS restrictions for authenticated requests, despite the presence of a safe `allow_origins` list.
**Prevention:** Rely strictly on an explicit whitelist of trusted origins in `settings.CORS_ORIGINS` when using `allow_credentials=True`. Never use wildcard regexes for allowed origins when credentials are permitted.

## 2024-05-24 - Jinja2 Template Injection/XSS in PDF Generation
**Vulnerability:** The Jinja2 `Environment` in `pdf_generator.py` was initialized without `autoescape` enabled. Since it defaults to `False`, rendering user-generated inputs into the HTML template for PDF generation can lead to Cross-Site Scripting (XSS) and Server-Side Template Injection (SSTI) vulnerabilities.
**Learning:** Jinja2 requires explicit `autoescape=select_autoescape(['html', 'xml'])` in `Environment` to properly sanitize inputs and prevent XSS/SSTI vulnerabilities when used to generate web-based resources or PDFs via HTML generation.
**Prevention:** Always verify that Jinja2 `Environment` is initialized with `autoescape` explicitly enabled when processing untrusted inputs.
