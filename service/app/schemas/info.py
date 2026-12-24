from typing import Literal

from pydantic import Field

from app.schemas.common import Schema


class ServiceInfo(Schema):
    name: str
    version: str
    purpose: str
    anomaly_definition: str
    horizons: str
    data: str
    forecast_models: list[str] = Field(description="Модели, которые считают прогноз через POST /forward")
    limitations: str


class Health(Schema):
    status: Literal["ok", "error"]
    database: Literal["ok", "error"]
    models_loaded: int
