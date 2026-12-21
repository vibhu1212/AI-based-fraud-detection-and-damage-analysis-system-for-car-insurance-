"""
Configuration management using Pydantic Settings.
Loads environment variables with validation.
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    APP_NAME: str = "InsurAI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS
    CORS_ORIGINS: list[str] = [
        "http://localhost:3000", "http://127.0.0.1:3000",
        "http://localhost:5173", "http://localhost:5174",
        "http://127.0.0.1:5173", "http://127.0.0.1:5174",
    ]

    # Database
    DATABASE_URL: str = "sqlite:///./insurai.db"

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"

    # Celery
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"

    # JWT
    JWT_SECRET_KEY: str = "dev-secret-key-change-in-production-1234567890"
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440 # 24 hours for dev
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Storage
    STORAGE_PATH: str = "./storage"

    # AI/ML
    OPENAI_API_KEY: Optional[str] = None
    OPENROUTER_API_KEY: Optional[str] = None
    OCR_ENGINE: str = "tesseract"
    DETECTION_MODEL_PATH: str = "./models/yolov8.pt"

    # Model Paths
    M2_MODEL_PATH: Optional[str] = "./models/yolo11n_vehicle.pt"
    M3_MODEL_PATH: Optional[str] = "./models/yolo11m_parts_seg.pt"
    M4_MODEL_PATH: Optional[str] = "./models/cardd_yolo11x_seg.pt"
    FRAUD_DETECTOR_MODEL_PATH: Optional[str] = None

    # Surveyor Assignment
    SENIOR_SURVEYOR_IDS: str = ""  # Comma-separated list of senior surveyor user IDs

    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()


def validate_production_settings(config: Settings = settings) -> None:
    """Fail closed when the deployment is not explicitly configured safely."""
    if config.DEBUG:
        return
    if config.JWT_SECRET_KEY == "dev-secret-key-change-in-production-1234567890" or len(config.JWT_SECRET_KEY) < 32:
        raise RuntimeError("Set a unique JWT_SECRET_KEY of at least 32 characters before production startup")
    if not config.CORS_ORIGINS or "*" in config.CORS_ORIGINS:
        raise RuntimeError("Production CORS_ORIGINS must be an explicit non-wildcard allowlist")
