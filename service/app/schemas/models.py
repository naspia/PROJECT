from pydantic import Field

from app.schemas.common import Horizon, MetricName, Schema, Split, Target


class ModelOut(Schema):
    id: str = Field(examples=["day-year"])
    name: str
    horizon: Horizon = Field(description="hour — на час вперёд, day — на завтра")
    target: Target = Field(description="month — порог узла за текущий месяц, year — за 12 прошлых месяцев")
    algorithm: str
    trained_on: str
    description: str
    can_predict: bool = Field(description="Можно ли вызвать модель через POST /forward")
    alarm_threshold: float | None = Field(description="Вероятность, с которой поднимается тревога")


class ComparisonRow(Schema):
    rank: int
    model_id: str
    model_name: str
    experiment_id: int
    value: float
    base_rate: float | None = Field(description="Доля аномальных часов: столько же даёт случайное угадывание по PR-AUC")
    note: str | None


class Comparison(Schema):
    metric: MetricName
    horizon: Horizon
    target: Target
    split: Split
    part: str
    rows: list[ComparisonRow]
