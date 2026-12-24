from datetime import datetime
from enum import StrEnum

from pydantic import Field, field_validator

from app.schemas.common import MetricName, Schema, Split

FIRST_YEAR, LAST_YEAR = 2022, 2026


class ExperimentSource(StrEnum):
    research = "research"
    api = "api"


class ExperimentStatus(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class ExperimentParams(Schema):
    """На каких часах и с какой долей тревог оценивать модель."""

    years: list[int] = Field(
        default_factory=lambda: list(range(FIRST_YEAR, LAST_YEAR + 1)),
        min_length=1,
        description="Годы проверки, от 2022 до 2026",
        examples=[[2024, 2025]],
    )
    zones: list[str] | None = Field(default=None, min_length=1, description="Зоны рынка. Не указаны — все")
    alarm_share: float = Field(
        default=0.02, gt=0, le=0.5, description="Какую долю самых рискованных часов считать тревогой"
    )

    @field_validator("years")
    @classmethod
    def _years_in_test_period(cls, years: list[int]) -> list[int]:
        wrong = [year for year in years if not FIRST_YEAR <= year <= LAST_YEAR]
        if wrong:
            raise ValueError(f"Проверка возможна только на годах {FIRST_YEAR}–{LAST_YEAR}, получено: {wrong}")
        return sorted(set(years))


class ExperimentCreate(Schema):
    name: str = Field(min_length=3, max_length=200, examples=["Проверка на 2025 году"])
    model_id: str = Field(examples=["day-year"])
    params: ExperimentParams = Field(default_factory=ExperimentParams)


class ExperimentOut(Schema):
    id: int
    name: str
    model_id: str
    source: ExperimentSource = Field(description="research — результат исследования, api — запущен через сервис")
    status: ExperimentStatus
    dataset_version: str
    params: ExperimentParams
    note: str | None
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class MetricOut(Schema):
    split: Split
    part: str = Field(description="Год, вид события или район; для total — all")
    name: MetricName
    value: float


class ExperimentMetrics(Schema):
    experiment_id: int
    status: ExperimentStatus
    metrics: list[MetricOut]
