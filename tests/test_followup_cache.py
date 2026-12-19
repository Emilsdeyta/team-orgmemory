"""Follow-ups are searched with the previous question; repeats come from a per-principal cache."""

import json

import pytest
from fastapi.testclient import TestClient

from orgmemory.app import api
from orgmemory.app.followup import followup, is_followup


@pytest.mark.parametrize(
    "text",
    [
        "And when did it change?",
        "what about the budget?",
        "Who sent it?",
        "When was that decided?",
        "and who?",
    ],
)
def test_short_questions_that_lean_back_are_followups(text):
    assert is_followup(text)


@pytest.mark.parametrize(
    "text",
    [
        "What is the litigation reserve?",
        "Who approved the Koch Hydrocarbon request for online trading under its new name in 2001 at all?",
        "",
    ],
)
def test_questions_that_stand_alone_are_not(text):
    assert not is_followup(text)


def test_followup_joins_the_last_nonempty_question():
    assert followup("When was it changed?", ["Who sends the spreadsheet", ""]) == (
        "Who sends the spreadsheet? When was it changed?"
    )
    assert followup("What is the reserve?", ["Who sends the spreadsheet?"]) == "What is the reserve?"
    assert followup("When was it changed?", None) == "When was it changed?"


@pytest.fixture()
def client(dev_cfg, monkeypatch):
    for cached in (api.config, api.pipeline, api.persona_specs):
        cached.cache_clear()
    monkeypatch.setattr(api, "config", lambda: dev_cfg)
    yield TestClient(api.app)
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()


def test_followup_is_searched_with_the_previous_question(client, monkeypatch):
    seen = []
    pipe = api.pipeline()
    real = pipe.ask

    def spy(text, who):
        seen.append(text)
        return real(text, who)

    monkeypatch.setattr(pipe, "ask", spy)
    body = client.post(
        "/ask",
        json={"question": "And when did it change?", "context": ["What is the litigation reserve?"]},
        headers={"X-Persona": "ceo"},
    ).json()
    assert seen == ["What is the litigation reserve? And when did it change?"]
    assert body["followup"] is True and body["asked_as"] == seen[0]


def test_repeated_question_is_cached_per_principal(client, monkeypatch):
    pipe = api.pipeline()
    calls = []
    real = pipe.ask

    def counting(text, who):
        calls.append(who.user_id)
        return real(text, who)

    monkeypatch.setattr(pipe, "ask", counting)
    q = {"question": "What is the litigation reserve?"}
    first = client.post("/ask", json=q, headers={"X-Persona": "ceo"}).json()
    again = client.post(
        "/ask", json={"question": "what is the litigation reserve"}, headers={"X-Persona": "ceo"}
    ).json()
    assert len(calls) == 1 and again["sentences"] == first["sentences"]
    client.post("/ask", json=q, headers={"X-Persona": "trader"})
    assert len(calls) == 2  # another principal never gets the cached answer

    def no_search(*args):
        raise AssertionError("a cached answer must not reach the pipeline")

    monkeypatch.setattr(pipe, "ask_steps", no_search)
    r = client.post("/ask/stream", json=q, headers={"X-Persona": "ceo"})
    blocks = r.text.strip().split("\n\n")
    assert len(blocks) == 1 and blocks[0].startswith("event: answer\n")
    assert json.loads(blocks[0].split("data: ", 1)[1])["sentences"] == first["sentences"]
