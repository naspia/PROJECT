"""Общие типы для всех маршрутов."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Generic, TypeVar

from fastapi import Path, Query
from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field

Item = TypeVar("Item")

# Самое большое число, которое помещается в столбец Integer в PostgreSQL.
MAX_INTEGER = 2**31 - 1


def _to_utc(value: datetime) -> datetime:
    """Переводит время в UTC. На самых краях календаря (годы 1 и 9999) перевести его нельзя."""
    try:
        return value.astimezone(UTC)
    except OverflowError:
        raise ValueError("Дата вне допустимых пределов") from None


UtcTime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


class Schema(BaseModel):
    """Базовая схема: читает объекты ORM и не принимает лишние поля."""

    model_config = ConfigDict(from_attributes=True, extra="forbid", protected_namespaces=())


class Horizon(StrEnum):
    hour = "hour"
    day = "day"


class Target(StrEnum):
    month = "month"
    year = "year"


class Split(StrEnum):
    total = "total"
    year = "year"
    event = "event"
    region = "region"


class MetricName(StrEnum):
    pr_auc = "pr_auc"
    roc_auc = "roc_auc"
    base_rate = "base_rate"
    lift = "lift"
    precision = "precision"
    recall = "recall"


class ErrorMessage(BaseModel):
    detail: str = Field(examples=["Эксперимент 999 не найден"])


class Page(Schema, Generic[Item]):
    """Страница списка: сколько всего записей и какие из них показаны."""

    total: int = Field(description="Сколько записей подходит под фильтры")
    limit: int
    offset: int
    items: list[Item]


Limit = Annotated[int, Query(ge=1, le=200, description="Сколько записей вернуть")]
Offset = Annotated[int, Query(ge=0, le=MAX_INTEGER, description="Сколько записей пропустить")]
ExperimentId = Annotated[int, Path(ge=1, le=MAX_INTEGER, description="Номер эксперимента из GET /experiments")]
