"""Пароли и токены: хеширование Argon2, выпуск и проверка JWT."""

from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash

from app.core.config import Settings

_hasher = PasswordHash.recommended()


class InvalidToken(Exception):
    """Токен подделан, просрочен или не содержит имени пользователя."""


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _hasher.verify(password, password_hash)


def create_access_token(username: str, settings: Settings) -> tuple[str, int]:
    """Возвращает токен и срок его жизни в секундах."""
    ttl = timedelta(minutes=settings.jwt_ttl_minutes)
    now = datetime.now(UTC)
    payload = {"sub": username, "iat": now, "exp": now + ttl}
    token = jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)
    return token, int(ttl.total_seconds())


def read_username(token: str, settings: Settings) -> str:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "sub"]},
        )
    except jwt.PyJWTError as error:
        raise InvalidToken from error
    return str(payload["sub"])
