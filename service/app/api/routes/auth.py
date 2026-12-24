from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select

from app.api.deps import SessionDep, SettingsDep
from app.core.security import create_access_token, hash_password, verify_password
from app.db.models import User
from app.schemas.auth import Token
from app.schemas.common import ErrorMessage

router = APIRouter(prefix="/auth", tags=["Вход"])

# Проверяется, если имени нет в базе: ответ занимает столько же времени, поэтому имена нельзя подобрать.
_UNKNOWN_USER_HASH = hash_password("no-such-user")


@router.post(
    "/token",
    summary="Получить токен по имени и паролю",
    responses={401: {"model": ErrorMessage, "description": "Неверное имя или пароль"}},
)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], session: SessionDep, settings: SettingsDep) -> Token:
    user = session.scalar(select(User).where(User.username == form.username))
    valid = verify_password(form.password, user.password_hash if user else _UNKNOWN_USER_HASH)
    if user is None or not valid:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Неверное имя или пароль", headers={"WWW-Authenticate": "Bearer"}
        )
    token, expires_in = create_access_token(user.username, settings)
    return Token(access_token=token, expires_in=expires_in)
