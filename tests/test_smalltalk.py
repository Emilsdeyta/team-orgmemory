"""Greetings and thanks are answered without a search; anything with content goes to the pipeline."""

import json

import pytest
from fastapi.testclient import TestClient

from orgmemory.app import api
from orgmemory.app.smalltalk import smalltalk


@pytest.mark.parametrize(
    "text,kind",
    [
        ("salam", "greeting"),
        ("Salam Mehin!", "greeting"),
        ("salam mehin", "greeting"),  # a known first name, even lower case
        ("Salam aleykum", "greeting"),
        ("Sabahınız xeyir!", "greeting"),
        ("sabahiniz xeyir", "greeting"),
        ("Salam, necəsən?", "greeting"),
        ("Hello team", "greeting"),
        ("hi!", "greeting"),
        ("Good morning, Rəşad xanım", "greeting"),
        ("what's up?", "greeting"),
        ("Привет!", "greeting"),
        ("Добрый день", "greeting"),
        ("Thanks!", "thanks"),
        ("thank you very much", "thanks"),
        ("sağ ol", "thanks"),
        ("Çox sağ olun, Mehin", "thanks"),
        ("Təşəkkürlər", "thanks"),
        ("tesekkur edirem", "thanks"),
        ("Спасибо большое!", "thanks"),
        ("salam, sağ ol", "thanks"),
        ("Mən kiməm?", "identity"),
        ("who am I?", "identity"),
        ("salam, mən kiməm?", "identity"),
        ("What is my name?", "identity"),
        ("What can I see?", "access"),
        ("hansı mailləri görürəm?", "access"),
        ("What can you do?", "help"),
        ("help", "help"),
        ("Kömək", "help"),
        ("Nə edə bilərsən?", "help"),
    ],
)
def test_smalltalk_is_recognised(text, kind):
    assert smalltalk(text, names=["Mehin"]) == kind


@pytest.mark.parametrize(
    "text",
    [
        "",
        "What is the litigation reserve?",
        "salam, what is the budget?",
        "Hi, can you summarise the reserve?",
        "thanks, and the budget for 2001?",
        "salam budget",
        "hello 2001",
        "Привет, какой бюджет?",
        "salam " * 30,
        "help me find the budget",
        "who is the CEO?",
        "What can I see about the Koch request?",
    ],
)
def test_content_goes_to_the_pipeline(text):
    assert smalltalk(text, names=["Mehin"]) is None


@pytest.fixture()
def client(dev_cfg, monkeypatch):
    for cached in (api.config, api.pipeline, api.persona_specs):
        cached.cache_clear()
    monkeypatch.setattr(api, "config", lambda: dev_cfg)
    yield TestClient(api.app)
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()


def test_ask_answers_a_greeting_without_the_pipeline(client, monkeypatch):
    def no_search(*args):
        raise AssertionError("small talk must not reach the pipeline")

    monkeypatch.setattr(api.pipeline(), "ask_steps", no_search)
    body = client.post("/ask", json={"question": "Salam!"}, headers={"X-Persona": "trader"}).json()
    assert body["smalltalk"] == "greeting" and not body["found"]
    assert body["sentences"] == body["sources"] == body["timeline"] == [] and body["scope"] == "accessible"
    r = client.post("/ask/stream", json={"question": "sağ ol"}, headers={"X-Persona": "ceo"})
    blocks = r.text.strip().split("\n\n")
    assert len(blocks) == 1 and blocks[0].startswith("event: answer\n")
    data = json.loads(blocks[0].split("data: ", 1)[1])
    assert data["smalltalk"] == "thanks" and data["scope"] == "all"
    assert (
        client.post("/ask", json={"question": "Salam!"}, headers={"X-Persona": "intruder"}).status_code == 401
    )


def test_real_questions_carry_smalltalk_null(client):
    body = client.post(
        "/ask", json={"question": "Salam, what is the litigation reserve?"}, headers={"X-Persona": "ceo"}
    ).json()
    assert body["smalltalk"] is None and body["found"]


def test_identity_and_access_carry_the_principal(client, monkeypatch):
    def no_search(*args):
        raise AssertionError("small talk must not reach the pipeline")

    monkeypatch.setattr(api.pipeline(), "ask_steps", no_search)
    body = client.post("/ask", json={"question": "who am I?"}, headers={"X-Persona": "trader"}).json()
    assert body["smalltalk"] == "identity" and body["about"]["role"] == "employee"
    assert body["about"]["departments"] == ["trading"]
    body = client.post("/ask", json={"question": "what can you do?"}, headers={"X-Persona": "trader"}).json()
    assert body["smalltalk"] == "help" and body["about"] is None
