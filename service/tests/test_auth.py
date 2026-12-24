from datetime import UTC, datetime, timedelta

import jwt
import pytest

SECRET = "test-secret-test-secret-test-secret-0000"


def test_wrong_password_is_rejected(client):
    response = client.post("/auth/token", data={"username": "admin", "password": "wrong-password"})
    assert response.status_code == 401


def test_unknown_user_is_rejected(client):
    response = client.post("/auth/token", data={"username": "nobody", "password": "test-password"})
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("method", "path"), [("delete", "/history"), ("delete", "/experiments/1"), ("post", "/experiments")]
)
def test_protected_routes_need_token(client, method, path):
    response = client.request(method, path, json={"name": "без токена", "model_id": "x"} if method == "post" else None)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def _token(secret: str = SECRET, algorithm: str = "HS256", **claims) -> dict[str, str]:
    payload = {"sub": "admin", "exp": datetime.now(UTC) + timedelta(minutes=5)} | claims
    return {"Authorization": f"Bearer {jwt.encode(payload, secret, algorithm=algorithm)}"}


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": "Bearer not-a-token"},
        _token(secret="another-secret-another-secret-000000000"),
        _token(exp=datetime.now(UTC) - timedelta(minutes=1)),
        _token(sub="deleted-user"),
    ],
    ids=["мусор", "чужой ключ", "просрочен", "нет пользователя"],
)
def test_bad_tokens_are_rejected(client, headers):
    assert client.delete("/history", headers=headers).status_code == 401
