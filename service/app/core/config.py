"""Настройки сервиса. Все секреты приходят из переменных окружения с приставкой MISO_."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVICE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MISO_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./miso.db"
    jwt_secret: SecretStr = Field(min_length=32, description="Ключ подписи токенов, не короче 32 символов")
    jwt_algorithm: str = "HS256"
    jwt_ttl_minutes: int = Field(default=60, ge=1, le=24 * 60)
    admin_username: str = Field(default="admin", min_length=3)
    admin_password: SecretStr = Field(min_length=8)
    artifacts_dir: Path = SERVICE_DIR / "artifacts"


@lru_cache
def get_settings() -> Settings:
    return Settings()
