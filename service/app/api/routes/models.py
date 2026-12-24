from typing import Annotated

from fastapi import APIRouter, Query
from sqlalchemy import select

from app.api.deps import ExperimentServiceDep, ForecastServiceDep, SessionDep
from app.db.models import ModelVersion
from app.schemas.common import ErrorMessage, Horizon, MetricName, Split, Target
from app.schemas.forecast import FeatureOut
from app.schemas.models import Comparison, ModelOut

router = APIRouter(prefix="/models", tags=["Модели"])


@router.get("", summary="Список моделей")
def list_models(session: SessionDep, horizon: Horizon | None = None, target: Target | None = None) -> list[ModelOut]:
    query = select(ModelVersion).order_by(ModelVersion.horizon, ModelVersion.target, ModelVersion.id)
    if horizon is not None:
        query = query.where(ModelVersion.horizon == horizon)
    if target is not None:
        query = query.where(ModelVersion.target == target)
    return [ModelOut.model_validate(model) for model in session.scalars(query)]


@router.get(
    "/compare",
    summary="Сравнить модели по метрике",
    responses={404: {"model": ErrorMessage, "description": "Нет результатов для такого разбиения"}},
)
def compare(
    service: ExperimentServiceDep,
    horizon: Horizon = Horizon.day,
    target: Target = Target.month,
    metric: MetricName = MetricName.pr_auc,
    split: Split = Split.total,
    part: Annotated[
        str, Query(description="total: all; year: 2022–2026; event: onset, continuation; region: north, central, south")
    ] = "all",
) -> Comparison:
    return service.compare(metric=metric, horizon=horizon, target=target, split=split, part=part)


@router.get(
    "/{model_id}/features",
    summary="Признаки модели",
    responses={
        400: {"model": ErrorMessage, "description": "У модели сохранены только результаты"},
        404: {"model": ErrorMessage, "description": "Нет такой модели"},
    },
)
def features(model_id: str, service: ForecastServiceDep) -> list[FeatureOut]:
    return service.features(model_id)
