"""Проверка запущенного сервиса настоящими HTTP-запросами. Только стандартная библиотека Python.

python tests/smoke.py                  — вход, прогноз, эксперимент, удаление
python tests/smoke.py --after-restart  — прогноз, сделанный до перезапуска, остался в истории
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = "http://localhost:8000"


def call(method: str, path: str, *, body: dict | None = None, form: dict | None = None, token: str | None = None):
    headers = {}
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    if form is not None:
        data = urllib.parse.urlencode(form).encode()
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(BASE_URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode()
            return response.status, json.loads(text) if text else None
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode() or "null")


def expect(actual, wanted, what: str) -> None:
    if actual != wanted:
        raise SystemExit(f"ОШИБКА: {what}: ожидалось {wanted}, получено {actual}")
    print(f"ок: {what}")


def read_env() -> dict[str, str]:
    lines = Path(__file__).resolve().parents[1].joinpath(".env").read_text("utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--after-restart", action="store_true")
    after_restart = parser.parse_args().after_restart

    status, health = call("GET", "/health")
    expect((status, health["status"]), (200, "ok"), "сервис и база готовы")
    if after_restart:
        expect(call("GET", "/history")[1]["total"], 1, "история сохранилась после перезапуска")
        return

    model_id = call("GET", "/info")[1]["forecast_models"][0]
    example = call("GET", "/examples?only_anomalies=true&limit=1")[1]["items"][0]
    question = {"model_id": model_id, "zone": example["zone"], "hour": example["hour"]}
    expect(call("POST", "/forward", body=question)[0], 201, "прогноз посчитан")
    expect(call("POST", "/forward", body=question | {"hour": "вчера"})[0], 422, "ошибка в данных замечена")
    expect(call("DELETE", "/history")[0], 401, "без токена удалить нельзя")

    env = read_env()
    form = {"username": env.get("MISO_ADMIN_USERNAME", "admin"), "password": env["MISO_ADMIN_PASSWORD"]}
    status, answer = call("POST", "/auth/token", form=form)
    expect(status, 200, "вход выполнен")
    token = answer["access_token"]

    body = {"name": "Проверка запуска", "model_id": model_id, "params": {"years": [2025]}}
    status, experiment = call("POST", "/experiments", body=body, token=token)
    expect(status, 201, "эксперимент принят")
    path = f"/experiments/{experiment['id']}"
    for _ in range(60):
        state = call("GET", path)[1]
        if state["status"] in {"done", "failed"}:
            break
        time.sleep(1)
    expect(state["status"], "done", "эксперимент посчитан")
    expect(call("DELETE", path, token=token)[0], 204, "эксперимент удалён")
    expect(call("GET", "/history")[1]["total"], 1, "прогноз записан в историю")


if __name__ == "__main__":
    main()
