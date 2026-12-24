from typing import Annotated

from fastapi import APIRouter, Body, Query, status

from app.api.deps import CurrentUser, ForecastServiceDep
from app.schemas.common import ErrorMessage, Limit, Offset, Page, UtcTime
from app.schemas.forecast import DeletedCount, ExampleOut, ForwardRequest, PredictionOut

router = APIRouter(tags=["Прогноз"])

ANOMALY_HOUR = {"model_id": "day-year", "zone": "AMMO", "hour": "2025-11-11T12:00:00Z"}
FORWARD_EXAMPLES = {
    "tomorrow": {"summary": "Прогноз на завтра: аномалия была, модель подняла тревогу", "value": ANOMALY_HOUR},
    "what_if": {
        "summary": "Что, если бы план рынка был спокойным",
        "value": ANOMALY_HOUR
        | {"changes": [{"feature": "da_sp_sum", "value": 6.8}, {"feature": "da12_k10", "value": -2.5}]},
    },
    "next_hour": {
        "summary": "Прогноз на час вперёд",
        "value": {"model_id": "hour-year", "zone": "ALTW", "hour": "2024-12-12T10:00:00Z"},
    },
    "miss": {
        "summary": "Ошибка модели: аномалия была, тревоги нет",
        "value": {"model_id": "day-year", "zone": "ALTW", "hour": "2025-11-12T01:00:00Z"},
    },
}


@router.get("/examples", summary="Готовые часы, для которых можно посчитать прогноз")
def list_examples(
    service: ForecastServiceDep,
    zone: Annotated[str | None, Query(examples=["ALTW"])] = None,
    episode: Annotated[str | None, Query(description="Название эпизода из поля episode")] = None,
    only_anomalies: Annotated[bool, Query(description="Только часы с аномалией")] = False,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[ExampleOut]:
    total, items = service.examples(
        zone=zone, episode=episode, only_anomalies=only_anomalies, limit=limit, offset=offset
    )
    return Page(total=total, limit=limit, offset=offset, items=items)


@router.post(
    "/forward",
    status_code=status.HTTP_201_CREATED,
    summary="Посчитать вероятность аномалии",
    responses={
        400: {"model": ErrorMessage, "description": "Модель не считает прогноз или такого признака нет"},
        404: {"model": ErrorMessage, "description": "Нет такой модели, зоны или часа"},
    },
)
def forward(
    request: Annotated[ForwardRequest, Body(openapi_examples=FORWARD_EXAMPLES)], service: ForecastServiceDep
) -> PredictionOut:
    """Берёт признаки готового часа, при желании заменяет часть из них (`changes`) и сохраняет ответ в историю."""
    return PredictionOut.model_validate(service.forward(request))


@router.get("/history", summary="История прогнозов")
def history(
    service: ForecastServiceDep,
    model_id: str | None = None,
    zone: str | None = None,
    alarm: Annotated[bool | None, Query(description="Только с тревогой или только без неё")] = None,
    created_from: UtcTime | None = None,
    created_to: UtcTime | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[PredictionOut]:
    total, items = service.history(
        model_id=model_id,
        zone=zone,
        alarm=alarm,
        created_from=created_from,
        created_to=created_to,
        limit=limit,
        offset=offset,
    )
    return Page(total=total, limit=limit, offset=offset, items=[PredictionOut.model_validate(item) for item in items])


@router.delete(
    "/history",
    summary="Удалить историю прогнозов (нужен токен)",
    responses={401: {"model": ErrorMessage, "description": "Нет токена или он недействителен"}},
)
def clear_history(
    service: ForecastServiceDep,
    _user: CurrentUser,
    created_to: Annotated[UtcTime | None, Query(description="Удалить только записи старше этого времени")] = None,
) -> DeletedCount:
    return DeletedCount(deleted=service.clear_history(created_to=created_to))
