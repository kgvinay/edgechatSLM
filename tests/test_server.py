from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from edgechat.server import app as app_module
    with patch.object(app_module, "setup_tracing"), patch.object(app_module, "start_metrics_server"):
        from edgechat.server.app import create_app
        application = create_app()
        with TestClient(application) as c:
            yield c, application


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client[0].get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


class TestReadinessEndpoint:
    def test_readiness_not_ready(self, client):
        response = client[0].get("/readiness")
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "not_ready"

    def test_readiness_ready(self, client):
        mock_engine = MagicMock()
        client[1].state.llm_engine = mock_engine
        response = client[0].get("/readiness")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"


class TestModelsEndpoint:
    def test_list_models(self, client):
        with patch("edgechat.server.routes._get_engine", return_value=MagicMock()):
            response = client[0].get("/v1/models")
            assert response.status_code == 200
            data = response.json()
            assert data["object"] == "list"
            assert len(data["data"]) >= 1
            assert data["data"][0]["id"] == "edgechat-1.5b-instruct"


class TestChatCompletions:
    def test_invalid_request_returns_422(self, client):
        response = client[0].post("/v1/chat/completions", json={})
        assert response.status_code == 422

    def test_missing_messages_returns_422(self, client):
        response = client[0].post("/v1/chat/completions", json={"model": "test"})
        assert response.status_code == 422
