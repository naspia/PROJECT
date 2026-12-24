from typing import Literal

from pydantic import Field

from app.schemas.common import Schema


class Token(Schema):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Срок жизни токена, секунд")
