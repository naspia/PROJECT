"""Эксперименты: просмотр сохранённых, запуск новых, сравнение моделей."""

import logging
import math
from collections.abc import Sequence
from datetime import datetime

import numpy as np
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from app.db.models import Experiment, Metric, ModelVersion, User, utc_now
from app.schemas.common import Horizon, MetricName, Split, Target
from app.schemas.experiments import (
    ExperimentCreate,
    ExperimentParams,
    ExperimentSource,
    ExperimentStatus,
    MetricOut,
)
from app.schemas.models import Comparison, ComparisonRow
from app.services.artifacts import Artifacts
from app.services.errors import BadRequest, Forbidden, NotFound
from app.services.metrics import evaluate

logger = logging.getLogger(__name__)

REGIONS = ("north", "central", "south")


def compute_metrics(artifacts: Artifacts, model_id: str, params: ExperimentParams) -> list[MetricOut]:
    """Оценивает сохранённые прогнозы модели на выбранных годах и зонах."""
    model = artifacts.models[model_id]
    saved = artifacts.saved_scores
    labels = saved.labels(model.target)
    selected = (labels >= 0) & np.isin(saved.year, params.years)
    if params.zones is not None:
        selected &= np.isin(saved.zone_index, [saved.zones.index(zone) for zone in params.zones])
    scores, calm = saved.scores(model_id), saved.calm(model.target)

    parts: list[tuple[Split, str, np.ndarray]] = [
        (Split.total, "all", selected),
        (Split.event, "onset", selected & calm),
        (Split.event, "continuation", selected & ~calm),
    ]
    parts += [(Split.year, str(year), selected & (saved.year == year)) for year in params.years]
    parts += [(Split.region, name, selected & (saved.region == code)) for code, name in enumerate(REGIONS)]

    metrics = []
    for split, part, mask in parts:
        if not labels[mask].any():
            continue
        values = evaluate(labels[mask].astype(np.int8), scores[mask], params.alarm_share)
        metrics += [
            MetricOut(split=split, part=part, name=MetricName(name), value=value)
            for name, value in values.items()
            if math.isfinite(value)
        ]
    if not metrics:
        raise BadRequest("В выбранных годах и зонах нет ни одной аномалии, оценивать нечего")
    return metrics


def run_experiment(experiment_id: int, sessions: sessionmaker[Session], artifacts: Artifacts) -> None:
    """Фоновая задача: считает метрики и переводит эксперимент в статус done или failed."""
    with sessions() as session:
        experiment = session.get(Experiment, experiment_id)
        if experiment is None:
            return
        experiment.status = ExperimentStatus.running
        session.commit()
        try:
            params = ExperimentParams.model_validate(experiment.params)
            metrics = compute_metrics(artifacts, experiment.model_id, params)
            experiment.metrics = [Metric(**metric.model_dump(mode="json")) for metric in metrics]
            experiment.status = ExperimentStatus.done
        except Exception as error:
            logger.exception("Эксперимент %s завершился с ошибкой", experiment_id)
            experiment.status = ExperimentStatus.failed
            experiment.error = str(error)
        experiment.finished_at = utc_now()
        try:
            session.commit()
        except StaleDataError:
            logger.info("Эксперимент %s удалили до конца расчёта", experiment_id)


def fail_interrupted(session: Session) -> None:
    """Расчёт идёт в памяти сервиса, поэтому после перезапуска незаконченные эксперименты уже не завершатся."""
    session.execute(
        update(Experiment)
        .where(Experiment.status.in_([ExperimentStatus.queued, ExperimentStatus.running]))
        .values(
            status=ExperimentStatus.failed,
            error="Сервис был перезапущен во время расчёта. Запустите эксперимент ещё раз.",
            finished_at=utc_now(),
        )
    )
    session.commit()


class ExperimentService:
    def __init__(self, session: Session, artifacts: Artifacts) -> None:
        self.session = session
        self.artifacts = artifacts

    def get(self, experiment_id: int) -> Experiment:
        experiment = self.session.get(Experiment, experiment_id)
        if experiment is None:
            raise NotFound(f"Эксперимент {experiment_id} не найден")
        return experiment

    def list(
        self,
        *,
        status: ExperimentStatus | None,
        source: ExperimentSource | None,
        model_id: str | None,
        horizon: Horizon | None,
        created_from: datetime | None,
        limit: int,
        offset: int,
    ) -> tuple[int, Sequence[Experiment]]:
        query = select(Experiment)
        if status is not None:
            query = query.where(Experiment.status == status)
        if source is not None:
            query = query.where(Experiment.source == source)
        if model_id is not None:
            query = query.where(Experiment.model_id == model_id)
        if horizon is not None:
            query = query.join(ModelVersion).where(ModelVersion.horizon == horizon)
        if created_from is not None:
            query = query.where(Experiment.created_at >= created_from)
        total = self.session.scalar(select(func.count()).select_from(query.subquery())) or 0
        return total, self.session.scalars(query.order_by(Experiment.id).limit(limit).offset(offset)).all()

    def metrics(self, experiment_id: int, *, split: Split | None, name: MetricName | None) -> Sequence[Metric]:
        query = select(Metric).where(Metric.experiment_id == experiment_id).order_by(Metric.id)
        if split is not None:
            query = query.where(Metric.split == split)
        if name is not None:
            query = query.where(Metric.name == name)
        return self.session.scalars(query).all()

    def create(self, request: ExperimentCreate, user: User) -> Experiment:
        model = self.artifacts.models.get(request.model_id)
        if model is None:
            raise NotFound(f"Модель {request.model_id} не найдена. Список моделей — GET /models")
        if not model.has_scores:
            raise BadRequest(f"Для модели {model.id} нет сохранённых прогнозов, новый эксперимент невозможен")
        unknown = sorted(set(request.params.zones or []) - set(self.artifacts.saved_scores.zones))
        if unknown:
            raise BadRequest(f"Неизвестные зоны: {', '.join(unknown)}")
        experiment = Experiment(
            name=request.name,
            model_id=model.id,
            source=ExperimentSource.api,
            status=ExperimentStatus.queued,
            dataset_version=self.artifacts.catalog.dataset_version,
            params=request.params.model_dump(mode="json"),
            created_by_id=user.id,
        )
        self.session.add(experiment)
        self.session.commit()
        return experiment

    def delete(self, experiment_id: int) -> None:
        experiment = self.get(experiment_id)
        if experiment.source == ExperimentSource.research:
            raise Forbidden("Результаты исследования удалять нельзя, только эксперименты, запущенные через сервис")
        self.session.delete(experiment)
        self.session.commit()

    def compare(self, *, metric: MetricName, horizon: Horizon, target: Target, split: Split, part: str) -> Comparison:
        """Модели по убыванию метрики. Сравниваются только сохранённые результаты исследования."""
        base = select(Metric).where(Metric.name == MetricName.base_rate).subquery()
        query = (
            select(Metric.value, base.c.value, Experiment, ModelVersion)
            .join(Experiment, Metric.experiment_id == Experiment.id)
            .join(ModelVersion, Experiment.model_id == ModelVersion.id)
            .outerjoin(
                base,
                (base.c.experiment_id == Metric.experiment_id)
                & (base.c.split == Metric.split)
                & (base.c.part == Metric.part),
            )
            .where(
                Metric.name == metric,
                Metric.split == split,
                Metric.part == part,
                Experiment.source == ExperimentSource.research,
                ModelVersion.horizon == horizon,
                ModelVersion.target == target,
            )
            .order_by(Metric.value.desc(), Experiment.id)
        )
        rows = [
            ComparisonRow(
                rank=rank,
                model_id=model.id,
                model_name=model.name,
                experiment_id=experiment.id,
                value=value,
                base_rate=base_rate,
                note=experiment.note,
            )
            for rank, (value, base_rate, experiment, model) in enumerate(self.session.execute(query), start=1)
        ]
        if not rows:
            raise NotFound(f"Нет результатов для части «{part}» разбиения «{split}»")
        return Comparison(metric=metric, horizon=horizon, target=target, split=split, part=part, rows=rows)
