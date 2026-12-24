def test_info_describes_service(client):
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert "MISO" in body["name"]
    assert body["forecast_models"]


def test_health_checks_database(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["models_loaded"] > 0


def test_swagger_documents_authorization(client):
    schema = client.get("/openapi.json").json()
    assert "OAuth2PasswordBearer" in schema["components"]["securitySchemes"]
    assert schema["paths"]["/experiments"]["post"]["security"]
    assert schema["paths"]["/history"]["delete"]["security"]


def test_root_leads_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"
