from fastapi import APIRouter, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app import __version__
from app.api.deps import ArtifactsDep, SessionDep
from app.schemas.info import Health, ServiceInfo

router = APIRouter(tags=["О сервисе"])


@router.get("/info", summary="Что это за сервис")
def info(artifacts: ArtifactsDep) -> ServiceInfo:
    return ServiceInfo(
        name="Аномалии цен на электроэнергию MISO",
        version=__version__,
        purpose=(
            "Показывает результаты исследования о скачках узловых цен на рынке электроэнергии MISO "
            "(Средний Запад США) и считает прогноз обученных моделей для готовых примеров."
        ),
        anomaly_definition=(
            "Аномалия — час, когда компонента перегрузки цены скачет сразу у 10 % узлов зоны или больше. "
            "Скачок узла — выше его 99-го перцентиля и выше 5 $/МВт·ч. Перцентиль берётся за текущий месяц "
            "(target=month) или за 12 прошлых месяцев (target=year), тогда порог известен заранее."
        ),
        horizons="hour — на час вперёд, day — на завтра, выпуск в 16:30 EST накануне",
        data=(
            "46 зон, почасовые данные с 2005 года. Проверка — январь 2022 – октябрь 2026 года, "
            "модели обучались только на более ранних часах."
        ),
        forecast_models=[model.id for model in artifacts.catalog.models if model.can_predict],
        limitations=(
            "Прогноз считается только для готовых часов 2022–2026 годов: моделям нужны цены всех узлов рынка. "
            "Сервис учебный и не предназначен для торговли."
        ),
    )


@router.get("/health", summary="Готов ли сервис", responses={503: {"model": Health}})
def health(response: Response, session: SessionDep, artifacts: ArtifactsDep) -> Health:
    try:
        session.execute(text("SELECT 1"))
        database = "ok"
    except SQLAlchemyError:
        database = "error"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Health(status=database, database=database, models_loaded=len(artifacts.models))
