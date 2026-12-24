from datetime import datetime

from pydantic import Field, field_validator

from app.schemas.common import Schema, UtcTime


class FeatureChange(Schema):
    """Замена одного признака: «что изменится, если…»."""

    feature: str = Field(description="Имя признака из GET /models/{id}/features", examples=["da12_k10"])
    value: float = Field(description="Новое значение", allow_inf_nan=False)


class AppliedChange(FeatureChange):
    before: float | None = Field(description="Каким признак был на самом деле; null — данных не было")


class ForwardRequest(Schema):
    model_id: str = Field(description="Модель с can_predict = true из GET /models", examples=["day-year"])
    zone: str = Field(description="Зона рынка MISO", examples=["AMMO"])
    hour: UtcTime = Field(
        description="Начало прогнозируемого часа с часовым поясом. Доступные часы — в GET /examples",
        examples=["2025-11-11T12:00:00Z"],
    )
    changes: list[FeatureChange] = Field(default_factory=list, max_length=20)

    @field_validator("hour")
    @classmethod
    def _whole_hour(cls, value: datetime) -> datetime:
        if value.minute or value.second or value.microsecond:
            raise ValueError("Нужно начало часа: минуты и секунды должны быть нулевыми")
        return value


class PredictionOut(Schema):
    id: int
    created_at: datetime
    model_id: str
    zone: str
    hour: datetime
    probability: float = Field(ge=0, le=1, description="Вероятность аномалии цены в этот час")
    alarm_threshold: float
    alarm: bool = Field(description="Поднимает ли модель тревогу")
    actual_anomaly: bool | None = Field(description="Была ли аномалия на самом деле")
    changes: list[AppliedChange]
    latency_ms: int


class DeletedCount(Schema):
    deleted: int


class ExampleOut(Schema):
    zone: str
    hour: datetime
    episode: str = Field(description="Откуда этот час: буря, обычный день и так далее")
    anomaly_month: bool = Field(description="Аномалия по порогу текущего месяца")
    anomaly_year: bool = Field(description="Аномалия по порогу за 12 прошлых месяцев")


class FeatureOut(Schema):
    name: str
    description: str
