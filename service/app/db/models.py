"""Таблицы базы данных (SQLAlchemy ORM)."""

from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


class UtcDateTime(TypeDecorator[datetime]):
    """Хранит время в UTC. SQLite теряет часовой пояс, поэтому при чтении он возвращается явно."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Время должно быть с часовым поясом")
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def utc_now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utc_now)


class ModelVersion(Base):
    """Модель исследования: что предсказывает, на чём обучена, умеет ли считать прогноз в сервисе."""

    __tablename__ = "model_versions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    horizon: Mapped[str] = mapped_column(String(16), index=True)
    target: Mapped[str] = mapped_column(String(16), index=True)
    algorithm: Mapped[str] = mapped_column(String(200))
    trained_on: Mapped[str] = mapped_column(String(100))
    description: Mapped[str] = mapped_column(Text)
    can_predict: Mapped[bool] = mapped_column(Boolean, default=False)
    alarm_threshold: Mapped[float | None] = mapped_column(Float)

    experiments: Mapped[list["Experiment"]] = relationship(back_populates="model")


class Experiment(Base):
    """Оценка модели: параметры, статус и ссылка на метрики."""

    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    model_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), index=True)
    source: Mapped[str] = mapped_column(String(16), index=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    dataset_version: Mapped[str] = mapped_column(String(64))
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    note: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    created_by_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utc_now)
    finished_at: Mapped[datetime | None] = mapped_column(UtcDateTime)

    model: Mapped[ModelVersion] = relationship(back_populates="experiments")
    metrics: Mapped[list["Metric"]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan", passive_deletes=True
    )


class Metric(Base):
    """Одно число: метрика `name` на части `part` разбиения `split`."""

    __tablename__ = "metrics"
    __table_args__ = (Index("ix_metrics_experiment_split", "experiment_id", "split"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"))
    split: Mapped[str] = mapped_column(String(16))
    part: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(32))
    value: Mapped[float] = mapped_column(Float)

    experiment: Mapped[Experiment] = relationship(back_populates="metrics")


class Prediction(Base):
    """История прогнозов, выданных через POST /forward."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, default=utc_now, index=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), index=True)
    zone: Mapped[str] = mapped_column(String(16), index=True)
    hour: Mapped[datetime] = mapped_column(UtcDateTime)
    probability: Mapped[float] = mapped_column(Float)
    alarm_threshold: Mapped[float] = mapped_column(Float)
    alarm: Mapped[bool] = mapped_column(Boolean, index=True)
    actual_anomaly: Mapped[bool | None] = mapped_column(Boolean)
    changes: Mapped[list] = mapped_column(JSON, default=list)
    latency_ms: Mapped[int] = mapped_column(Integer)
