"""Сборка приложения FastAPI."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy.exc import DataError
from starlette.middleware.base import RequestResponseEndpoint

from app import __version__
from app.api.routes import auth, experiments, forecast, info, models
from app.core.config import get_settings
from app.db.session import get_session_factory
from app.services.artifacts import get_artifacts
from app.services.errors import ServiceError
from app.services.experiments import fail_interrupted
from app.services.seed import seed_admin, seed_research

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Запросов в работе меньше, чем соединений с базой (50, см. app/db/session.py): иначе они ждут друг друга.
MAX_ACTIVE_REQUESTS = 40

DESCRIPTION = """
Результаты исследования аномалий цен на рынке электроэнергии MISO и прогноз обученных моделей.

**С чего начать**

1. `GET /models/compare` — какие модели лучше.
2. `GET /examples` — выберите зону и час, затем отправьте их в `POST /forward`.
3. Чтобы запускать эксперименты и удалять записи, нажмите **Authorize** и войдите под администратором.
"""


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Таблицы создаёт Alembic до запуска. Здесь читаются файлы моделей и наполняется база."""
    artifacts = get_artifacts()
    artifacts.load_all()
    with get_session_factory()() as session:
        seed_admin(session, get_settings())
        seed_research(session, artifacts)
        fail_interrupted(session)
    yield


def handle_service_error(_request: Request, error: ServiceError) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=error.status_code)


def handle_validation_error(_request: Request, error: RequestValidationError) -> JSONResponse:
    """Называет место и причину ошибки. Присланные значения не повторяет: NaN, например, в JSON записать нельзя."""
    detail = [{"type": item["type"], "loc": item["loc"], "msg": item["msg"]} for item in error.errors()]
    return JSONResponse({"detail": detail}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)


def handle_data_error(_request: Request, error: DataError) -> JSONResponse:
    """PostgreSQL не хранит некоторые значения, например строку с нулевым символом. Это ошибка в запросе."""
    logger.warning("База данных не приняла значение: %s", error.orig)
    return JSONResponse({"detail": "База данных не принимает такое значение"}, status_code=status.HTTP_400_BAD_REQUEST)


def create_app() -> FastAPI:
    app = FastAPI(title="Аномалии цен MISO", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    app.add_exception_handler(ServiceError, handle_service_error)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    app.add_exception_handler(DataError, handle_data_error)
    slots = asyncio.Semaphore(MAX_ACTIVE_REQUESTS)

    @app.middleware("http")
    async def queue_extra_requests(request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Лишние запросы ждут своей очереди, а не занимают соединения с базой."""
        async with slots:
            return await call_next(request)

    for module in (info, auth, models, forecast, experiments):
        app.include_router(module.router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs", status_code=status.HTTP_307_TEMPORARY_REDIRECT)

    return app


app = create_app()
