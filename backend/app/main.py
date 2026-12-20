import sys
from pathlib import Path
_backend_root = Path(__file__).resolve().parent.parent
if str(_backend_root) not in sys.path:
    sys.path.insert(0, str(_backend_root))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings, validate_production_settings
from app.api import health, auth, claims, surveyor, policies, websocket, audit, profile, storage, icve, vehicle_override, modules

# Initialize FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-powered insurance claim processing with P0 Master Locks",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json"
)

# Configure CORS
# 🛡️ Security: Relying on explicit whitelist in settings.CORS_ORIGINS
# using allow_origin_regex=".*" with allow_credentials=True is insecure
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router, prefix="/api", tags=["Health"])
# Same handler again at the root, so a bare `GET /health` also answers 200.
# Health checkers conventionally probe `/health`; before this alias we logged
# 215 `GET /health ... 404` from localhost. Both paths share one response model,
# so the two cannot drift apart.
app.include_router(health.router, tags=["Health"])
app.include_router(auth.router, prefix="/api/auth", tags=["Authentication"])
app.include_router(profile.router, prefix="/api/users", tags=["Profile"])
app.include_router(claims.router, prefix="/api/claims", tags=["Claims"])
app.include_router(surveyor.router, prefix="/api/surveyor", tags=["Surveyor"])
app.include_router(policies.router, prefix="/api/policies", tags=["Policies"])
app.include_router(audit.router, tags=["Audit"])
app.include_router(websocket.router, tags=["WebSocket"])
app.include_router(storage.router, prefix="/api/storage", tags=["Storage"])
app.include_router(icve.router, prefix="/api/icve", tags=["ICVE"])
app.include_router(vehicle_override.router, tags=["Vehicle"])
from app.api import metrics, explanations
app.include_router(metrics.router, prefix="/api", tags=["Metrics"])
app.include_router(explanations.router, prefix="/api", tags=["Explanations"])
app.include_router(modules.router, prefix="/api", tags=["Module Testing"])
from app.api import pipeline_api
app.include_router(pipeline_api.router, prefix="/api", tags=["Pipeline"])


@app.get("/v1/models", tags=["Discovery"])
async def openai_compatible_model_list():
    """OpenAI-shaped ``GET /v1/models`` — returns an **empty** list.

    Something on this machine polls ``GET /v1/models`` against the backend and
    was logging a stream of 404s into the terminal (owner report,
    2026-10-02). The caller was never identified: no file in the repository
    requests that path (grep over ``.py/.ts/.tsx/.js/.html/.env/.sh``), no
    OpenCode/provider config points at ``127.0.0.1:8000``, a decoy server on
    port 8001 received no probes at all, and live ``ss`` sampling over 105 s
    saw only this machine's own batch script and idle keep-alive sockets.
    Investigation recorded in ``docs/work_log.md``.

    Answering is preferable to 404 noise for a path that is a de-facto
    standard, and the honest answer for *this* service is "none": the backend
    does not expose an OpenAI-compatible chat API, so ``data`` is deliberately
    empty. That also makes the route safe — an SDK that discovers it will find
    zero models and move on rather than adopting the claim pipeline as an LLM
    provider. It serves no model weights and exposes no inference surface.
    """
    return {"object": "list", "data": []}


@app.on_event("startup")
async def startup_event():
    """Application startup tasks."""
    import logging
    validate_production_settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True
    )
    print(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} starting...")
    print(f"📍 Environment: {'Development' if settings.DEBUG else 'Production'}")
    print(f"🔒 P0 Master Locks: ENFORCED")
    print(f"✅ AI Drafts, Human Approves: ACTIVE")


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown tasks."""
    print(f"👋 {settings.APP_NAME} shutting down...")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        reload_dirs=["app"] if settings.DEBUG else None
    )
