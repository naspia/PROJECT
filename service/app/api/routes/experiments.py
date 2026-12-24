from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Body, Depends, status
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import ArtifactsDep, CurrentUser, ExperimentServiceDep
from app.db.session import get_session_factory
from app.schemas.common import ErrorMessage, ExperimentId, Horizon, Limit, MetricName, Offset, Page, Split, UtcTime
from app.schemas.experiments import (
    ExperimentCreate,
    ExperimentMetrics,
    ExperimentOut,
    ExperimentSource,
    ExperimentStatus,
    MetricOut,
)
from app.services.experiments import run_experiment

router = APIRouter(prefix="/experiments", tags=["Эксперименты"])

EXPERIMENT_EXAMPLES = {
    "one_year": {
        "summary": "Как модель сработала в 2025 году",
        "value": {"name": "Прогноз на завтра, 2025 год", "model_id": "day-year", "params": {"years": [2025]}},
    },
    "zones": {
        "summary": "Две зоны, тревога на 5 % самых рискованных часов",
        "value": {
            "name": "Час вперёд, зоны ALTW и MEC",
            "model_id": "hour-year",
            "params": {"years": [2024, 2025], "zones": ["ALTW", "MEC"], "alarm_share": 0.05},
        },
    },
}

NOT_FOUND = {404: {"model": ErrorMessage, "description": "Нет такого эксперимента"}}
RESEARCH_ONLY = {403: {"model": ErrorMessage, "description": "Результат исследования удалить нельзя"}}
NO_TOKEN = {401: {"model": ErrorMessage, "description": "Нет токена или он недействителен"}}


@router.get("", summary="Список экспериментов")
def list_experiments(
    service: ExperimentServiceDep,
    status: ExperimentStatus | None = None,
    source: ExperimentSource | None = None,
    model_id: str | None = None,
    horizon: Horizon | None = None,
    created_from: UtcTime | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[ExperimentOut]:
    total, items = service.list(
        status=status,
        source=source,
        model_id=model_id,
        horizon=horizon,
        created_from=created_from,
        limit=limit,
        offset=offset,
    )
    return Page(total=total, limit=limit, offset=offset, items=[ExperimentOut.model_validate(item) for item in items])


@router.get("/{experiment_id}", summary="Один эксперимент", responses=NOT_FOUND)
def get_experiment(experiment_id: ExperimentId, service: ExperimentServiceDep) -> ExperimentOut:
    return ExperimentOut.model_validate(service.get(experiment_id))


@router.get("/{experiment_id}/metrics", summary="Метрики эксперимента", responses=NOT_FOUND)
def get_metrics(
    experiment_id: ExperimentId,
    service: ExperimentServiceDep,
    split: Split | None = None,
    name: MetricName | None = None,
) -> ExperimentMetrics:
    """Метрики целиком (`total`), по годам (`year`), по виду события (`event`) и по районам (`region`)."""
    experiment = service.get(experiment_id)
    metrics = service.metrics(experiment_id, split=split, name=name)
    return ExperimentMetrics(
        experiment_id=experiment.id,
        status=experiment.status,
        metrics=[MetricOut.model_validate(metric) for metric in metrics],
    )


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    summary="Запустить эксперимент (нужен токен)",
    responses={
        400: {"model": ErrorMessage, "description": "Для модели или зон нет данных"},
        404: {"model": ErrorMessage, "description": "Нет такой модели"},
        **NO_TOKEN,
    },
)
def create_experiment(
    request: Annotated[ExperimentCreate, Body(openapi_examples=EXPERIMENT_EXAMPLES)],
    background: BackgroundTasks,
    user: CurrentUser,
    service: ExperimentServiceDep,
    artifacts: ArtifactsDep,
    sessions: Annotated[sessionmaker[Session], Depends(get_session_factory)],
) -> ExperimentOut:
    """Оценивает сохранённые прогнозы модели на выбранных годах и зонах. Расчёт идёт в фоне, итог — в поле `status`."""
    experiment = service.create(request, user)
    background.add_task(run_experiment, experiment.id, sessions, artifacts)
    return ExperimentOut.model_validate(experiment)


@router.delete(
    "/{experiment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Удалить свой эксперимент (нужен токен)",
    responses={
        403: {"model": ErrorMessage, "description": "Результат исследования удалить нельзя"},
        **NOT_FOUND,
        **NO_TOKEN,
    },
)
def delete_experiment(experiment_id: ExperimentId, service: ExperimentServiceDep, _user: CurrentUser) -> None:
    service.delete(experiment_id)
