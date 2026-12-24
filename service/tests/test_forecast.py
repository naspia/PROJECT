import json

import numpy as np
import pytest

from app.services.artifacts import get_artifacts


@pytest.fixture
def example(client) -> dict:
    items = client.get("/examples", params={"only_anomalies": True, "limit": 1}).json()["items"]
    assert items
    return items[0]


@pytest.fixture
def model_id(client) -> str:
    return client.get("/info").json()["forecast_models"][0]


def _body(example: dict, model_id: str, **extra) -> dict:
    return {"model_id": model_id, "zone": example["zone"], "hour": example["hour"], **extra}


def test_forward_returns_probability_and_saves_history(client, example, model_id):
    response = client.post("/forward", json=_body(example, model_id))
    assert response.status_code == 201, response.text
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["alarm"] == (body["probability"] >= body["alarm_threshold"])

    history = client.get("/history").json()
    assert history["total"] == 1
    assert history["items"][0] == body


def test_forward_matches_research(client):
    """Сервис обязан выдавать те же числа, что получены в исследовании."""
    artifacts = get_artifacts()
    examples = artifacts.examples
    for model in artifacts.catalog.models:
        if not model.can_predict:
            continue
        expected = examples.expected(model.id)
        for row in np.linspace(0, len(examples) - 1, 25, dtype=int):
            actual = artifacts.predict(model.id, examples.features(model.feature_set, row))
            assert actual == pytest.approx(float(expected[row]), abs=1e-5), (model.id, row)


def test_changed_feature_moves_forecast(client, example):
    """«Что, если план рынка спокойный»: прежнее значение видно в ответе, вероятность меняется."""
    plain = client.post("/forward", json=_body(example, "day-year")).json()
    changes = [{"feature": "da12_k10", "value": 0.0}, {"feature": "h_n24", "value": 0.0}]
    response = client.post("/forward", json=_body(example, "day-year", changes=changes))
    assert response.status_code == 201, response.text
    body = response.json()
    assert [(item["feature"], item["value"]) for item in body["changes"]] == [("da12_k10", 0.0), ("h_n24", 0.0)]
    assert all(item["before"] is None or isinstance(item["before"], float) for item in body["changes"])
    assert body["probability"] != plain["probability"]


def test_features_are_described_and_belong_to_model(client):
    for model in client.get("/models").json():
        if not model["can_predict"]:
            continue
        features = client.get(f"/models/{model['id']}/features").json()
        names = [item["name"] for item in features]
        assert len(names) == len(set(names)) > 100
        assert all(item["description"] for item in features)
    day_year = {item["name"] for item in client.get("/models/day-year/features").json()}
    assert "da12_k10" in day_year
    assert "sim_p" not in day_year, "этот признак есть в общем наборе, но модель day-year его не использует"


def test_feature_of_another_model_is_bad_request(client, example):
    changes = [{"feature": "sim_p", "value": 1.0}]
    assert client.post("/forward", json=_body(example, "day-year", changes=changes)).status_code == 400
    assert client.post("/forward", json=_body(example, "day-month", changes=changes)).status_code == 201


@pytest.mark.parametrize("path", ["/forward", "/experiments"])
def test_examples_from_swagger_work(client, token, path):
    """Кнопка Try it out подставляет эти запросы, поэтому они обязаны работать."""
    content = client.get("/openapi.json").json()["paths"][path]["post"]["requestBody"]["content"]
    examples = content["application/json"]["examples"]
    assert len(examples) >= 2
    for name, item in examples.items():
        response = client.post(path, json=item["value"], headers=token)
        assert response.status_code == 201, (name, response.text)


def test_unknown_feature_is_bad_request(client, example, model_id):
    changes = [{"feature": "нет такого признака", "value": 1.0}]
    assert client.post("/forward", json=_body(example, model_id, changes=changes)).status_code == 400


def test_model_without_files_is_bad_request(client, example):
    saved_only = next(model["id"] for model in client.get("/models").json() if not model["can_predict"])
    assert client.post("/forward", json=_body(example, saved_only)).status_code == 400


@pytest.mark.parametrize("field", ["zone", "model_id"])
def test_unknown_zone_or_model_is_not_found(client, example, model_id, field):
    body = _body(example, model_id) | {field: "НЕТ"}
    assert client.post("/forward", json=body).status_code == 404


@pytest.mark.parametrize(
    "broken",
    [
        {"hour": "2025-11-12T01:30:00Z"},
        {"hour": "2025-11-12T01:00:00"},
        {"hour": "вчера"},
        {"hour": "0001-01-01T00:00:00+01:00"},
        {"zone": None},
        {"extra_field": 1},
        {"changes": [{"feature": "temp", "value": "жарко"}]},
    ],
    ids=["не начало часа", "нет часового пояса", "не время", "край календаря", "нет зоны", "лишнее поле", "не число"],
)
def test_wrong_input_is_422(client, example, model_id, broken):
    assert client.post("/forward", json=_body(example, model_id) | broken).status_code == 422


def test_nan_is_422(client, example):
    """NaN в JSON записать нельзя, но прислать его могут. Сервис называет ошибку, а не падает."""
    body = _body(example, "day-year", changes=[{"feature": "da12_k10", "value": float("nan")}])
    response = client.post("/forward", content=json.dumps(body), headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "changes", 0, "value"]


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/history", {"created_from": "0001-01-01T00:00:00+01:00"}),
        ("/experiments", {"created_from": "9999-12-31T23:00:00-05:00"}),
        ("/history", {"offset": 10**20}),
        ("/experiments/99999999999999999999", {}),
        ("/experiments/0", {}),
    ],
    ids=["дата до начала календаря", "дата после конца календаря", "огромный сдвиг", "огромный номер", "номер 0"],
)
def test_out_of_range_values_are_422(client, path, params):
    assert client.get(path, params=params).status_code == 422


def test_history_filters_and_pages(client, model_id):
    examples = client.get("/examples", params={"limit": 3}).json()["items"]
    for item in examples:
        assert client.post("/forward", json=_body(item, model_id)).status_code == 201

    page = client.get("/history", params={"limit": 2, "offset": 2}).json()
    assert (page["total"], len(page["items"])) == (3, 1)
    zone = examples[0]["zone"]
    by_zone = client.get("/history", params={"zone": zone}).json()
    assert by_zone["total"] == sum(item["zone"] == zone for item in examples)
    alarms = client.get("/history", params={"alarm": True}).json()["total"]
    quiet = client.get("/history", params={"alarm": False}).json()["total"]
    assert alarms + quiet == 3
    assert client.get("/history", params={"limit": 0}).status_code == 422


def test_clear_history(client, token, example, model_id):
    client.post("/forward", json=_body(example, model_id))
    old = client.delete("/history", headers=token, params={"created_to": "2020-01-01T00:00:00Z"})
    assert old.json() == {"deleted": 0}
    assert client.delete("/history", headers=token).json() == {"deleted": 1}
    assert client.get("/history").json()["total"] == 0
