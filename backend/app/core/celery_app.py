from celery import Celery
from app.config import settings

celery_app = Celery(
    "worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    include=[
        "app.tasks.pipeline",
        "app.tasks.icve_calculation_v2",
        "app.tasks.pdf_generation",
    ],
    task_routes={
        "app.tasks.*": {"queue": "main-queue"},
        "app.tasks.ai.*": {"queue": "ai-queue"},
    },
)
