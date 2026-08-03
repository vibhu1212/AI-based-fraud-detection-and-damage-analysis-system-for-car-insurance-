## 2026-07-03 - Fix Unauthenticated File Download
**Vulnerability:** The /api/storage/ endpoint lacked authentication, allowing anyone with a file URL to download sensitive media files.
**Learning:** Always secure endpoints that serve user data or files, even if they seem like simple utility endpoints. Defense in depth is necessary.
**Prevention:** Apply `Depends(get_current_user)` or an appropriate authorization check to all endpoints exposing sensitive resources.
## 2026-07-04 - Fix Unauthenticated Pipeline Execution API
**Vulnerability:** The /api/pipeline/run endpoint lacked authentication, allowing unauthenticated attackers to execute resource-heavy machine learning models.
**Learning:** Always secure endpoints that trigger expensive computational processes to prevent Denial of Service (DoS) and resource exhaustion attacks. However, ensure that infrastructure endpoints (like health checks) remain unauthenticated to prevent service outages.
**Prevention:** Apply `Depends(get_current_user)` to all computationally expensive endpoints, but explicitly exclude health checks.
