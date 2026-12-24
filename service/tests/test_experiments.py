import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.db.models import Experiment
from app.db.session import get_session_factory
from app.main import create_app
from app.services import experiments


def test_research_results_are_listed(client):
    page = client.get("/experiments", params={"source": "research", "limit": 5}).json()
    assert page["total"] >= 5
    assert len(page["items"]) == 5
    assert {item["status"] for item in page["items"]} == {"done"}


def test_filter_by_horizon(client):
    models = {model["id"]: model["horizon"] for model in client.get("/models").json()}
    items = client.get("/experiments", params={"horizon": "day", "limit": 200}).json()["items"]
    assert items
    assert {models[item["model_id"]] for item in items} == {"day"}


def test_metrics_by_year(client):
    experiment = client.get("/experiments", params={"limit": 1}).json()["items"][0]
    metrics = client.get(f"/experiments/{experiment['id']}/metrics", params={"split": "year", "name": "pr_auc"}).json()
    assert [item["part"] for item in metrics["metrics"]] == ["2022", "2023", "2024", "2025", "2026"]


def test_unknown_experiment_is_404(client):
    assert client.get("/experiments/999999").status_code == 404
    assert client.get("/experiments/999999/metrics").status_code == 404


def test_run_experiment_and_delete_it(client, token):
    model_id = client.get("/info").json()["forecast_models"][0]
    body = {"name": "Проверка на 2025 году", "model_id": model_id, "params": {"years": [2025], "alarm_share": 0.02}}
    response = client.post("/experiments", json=body, headers=token)
    assert response.status_code == 201, response.text
    created = response.json()
    assert (created["status"], created["source"]) == ("queued", "api")

    finished = client.get(f"/experiments/{created['id']}").json()
    assert finished["status"] == "done", finished["error"]
    metrics = client.get(f"/experiments/{created['id']}/metrics").json()["metrics"]
    value = {(item["split"], item["part"], item["name"]): item["value"] for item in metrics}

    research = client.get("/experiments", params={"model_id": model_id, "source": "research"}).json()["items"][0]
    saved = client.get(f"/experiments/{research['id']}/metrics", params={"split": "year", "name": "pr_auc"}).json()
    expected = next(item["value"] for item in saved["metrics"] if item["part"] == "2025")
    assert value["total", "all", "pr_auc"] == pytest.approx(expected, abs=5e-4)

    assert client.delete(f"/experiments/{created['id']}", headers=token).status_code == 204
    assert client.get(f"/experiments/{created['id']}").status_code == 404


def test_research_result_cannot_be_deleted(client, token):
    experiment = client.get("/experiments", params={"source": "research", "limit": 1}).json()["items"][0]
    assert client.delete(f"/experiments/{experiment['id']}", headers=token).status_code == 403


@pytest.mark.parametrize(
    ("params", "code"),
    [({"years": [1999]}, 422), ({"years": []}, 422), ({"alarm_share": 0}, 422), ({"zones": ["НЕТ"]}, 400)],
)
def test_wrong_parameters(client, token, params, code):
    model_id = client.get("/info").json()["forecast_models"][0]
    body = {"name": "Неверные параметры", "model_id": model_id, "params": params}
    assert client.post("/experiments", json=body, headers=token).status_code == code


def test_compare_models(client):
    table = client.get("/models/compare", params={"horizon": "hour", "target": "month"}).json()
    values = [row["value"] for row in table["rows"]]
    assert len(values) >= 3
    assert values == sorted(values, reverse=True)
    assert client.get("/models/compare", params={"split": "year", "part": "1999"}).status_code == 404


def test_experiment_deleted_while_running(client, token, monkeypatch):
    """Эксперимент удалили, пока он считался: фоновый расчёт завершается без ошибки."""
    compute = experiments.compute_metrics

    def delete_then_compute(*args):
        with get_session_factory()() as session:
            session.execute(delete(Experiment).where(Experiment.source == "api"))
            session.commit()
        return compute(*args)

    monkeypatch.setattr(experiments, "compute_metrics", delete_then_compute)
    body = {"name": "Удалённый на ходу", "model_id": "day-year", "params": {"years": [2025]}}
    experiment_id = client.post("/experiments", json=body, headers=token).json()["id"]
    assert client.get(f"/experiments/{experiment_id}").status_code == 404


def test_experiment_interrupted_by_restart_is_failed(client, token):
    """Расчёт идёт в памяти сервиса. Если сервис остановили, эксперимент не должен вечно считаться запущенным."""
    body = {"name": "Прерванный", "model_id": "day-year", "params": {"years": [2025]}}
    experiment_id = client.post("/experiments", json=body, headers=token).json()["id"]
    with get_session_factory()() as session:
        session.get(Experiment, experiment_id).status = "running"
        session.commit()

    with TestClient(create_app()) as restarted:
        experiment = restarted.get(f"/experiments/{experiment_id}").json()
    assert experiment["status"] == "failed"
    assert "перезапущен" in experiment["error"]
