import pytest
from fastapi.testclient import TestClient

from orgmemory.app import api


@pytest.fixture()
def client(dev_cfg, monkeypatch):
    api.config.cache_clear()
    api.pipeline.cache_clear()
    monkeypatch.setattr(api, "config", lambda: dev_cfg)
    yield TestClient(api.app)
    api.pipeline.cache_clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ask_as_executive(client):
    r = client.post(
        "/ask", json={"question": "What is the litigation reserve?"}, headers={"X-Persona": "ceo"}
    )
    body = r.json()
    assert r.status_code == 200 and body["found"] and body["sources"][0]["doc_id"] == "toy-03"


def test_ask_as_employee_without_access(client):
    r = client.post(
        "/ask", json={"question": "What is the litigation reserve?"}, headers={"X-Persona": "trader"}
    )
    body = r.json()
    assert (
        r.status_code == 200 and not body["found"] and body["sources"] == [] and body["scope"] == "accessible"
    )


def test_unknown_persona_is_rejected(client):
    r = client.post("/ask", json={"question": "budget?"}, headers={"X-Persona": "intruder"})
    assert r.status_code == 401


def test_personas_listed(client):
    assert {p["id"] for p in client.get("/personas").json()} >= {"ceo", "trader"}
