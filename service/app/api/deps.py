"""Зависимости маршрутов: сессия базы, текущий пользователь, сервисы."""

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import InvalidToken, read_username
from app.db.models import User
from app.db.session import get_session
from app.services.artifacts import Artifacts, get_artifacts
from app.services.experiments import ExperimentService
from app.services.forecast import ForecastService

SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionDep = Annotated[Session, Depends(get_session)]
ArtifactsDep = Annotated[Artifacts, Depends(get_artifacts)]

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token", description="Имя и пароль администратора из файла .env")


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)], session: SessionDep, settings: SettingsDep) -> User:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Токен недействителен или просрочен. Получите новый через POST /auth/token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        username = read_username(token, settings)
    except InvalidToken as error:
        raise unauthorized from error
    user = session.scalar(select(User).where(User.username == username))
    if user is None:
        raise unauthorized
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def get_forecast_service(session: SessionDep, artifacts: ArtifactsDep) -> ForecastService:
    return ForecastService(session, artifacts)


def get_experiment_service(session: SessionDep, artifacts: ArtifactsDep) -> ExperimentService:
    return ExperimentService(session, artifacts)


ForecastServiceDep = Annotated[ForecastService, Depends(get_forecast_service)]
ExperimentServiceDep = Annotated[ExperimentService, Depends(get_experiment_service)]
