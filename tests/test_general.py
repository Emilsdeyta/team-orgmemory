"""General-knowledge answers: only behind the flag, only when the mail has nothing, NOT_FOUND declines."""

import json
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from orgmemory.app import api
from orgmemory.app.general import general_answer, is_clock_question, messages


class Fake:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list = []

    def generate(self, batch, max_new_tokens):
        self.prompts.extend(batch)
        return [self.reply for _ in batch]


@pytest.mark.parametrize(
    "text",
    [
        "What was the current time?",
        "what time is it",
        "Saat neçədir?",
        "Bu gün ayın neçəsidir?",
        "Который час?",
        "What is today's date?",
    ],
)
def test_clock_questions(text):
    assert is_clock_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "What time is the weekly gas conference call?",
        "What date was the Koch contract signed?",
        "What is the date of the board meeting?",
        "What is the litigation reserve?",
        "Who is Jeff Skilling?",
    ],
)
def test_other_questions_are_not_clock_questions(text):
    assert not is_clock_question(text)


def test_prompt_carries_the_clock_and_the_user():
    system = messages("What time is it?", datetime(2026, 12, 19, 17, 5), "Emil Memmedov", "CEO")[0]["content"]
    assert "Saturday 19 December 2026" in system and "17:05" in system and "Emil Memmedov (CEO)" in system


def test_company_profile_goes_into_the_prompt():
    profile = "An energy company."
    system = messages("What do we do?", datetime(2026, 12, 19), "x", company=profile)[0]["content"]
    assert "About the company: An energy company." in system
    assert "About the company" not in messages("q", datetime(2026, 12, 19), "x")[0]["content"]


def test_not_found_reply_declines():
    assert general_answer(Fake("NOT_FOUND"), "What is the West budget?", datetime.now(), "x") is None
    assert general_answer(Fake(" Paris. "), "Capital of France?", datetime.now(), "x") == "Paris."


@pytest.fixture()
def client(dev_cfg, monkeypatch):
    for cached in (api.config, api.pipeline, api.persona_specs):
        cached.cache_clear()
    yield lambda cfg: (monkeypatch.setattr(api, "config", lambda: cfg), TestClient(api.app))[1]
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()


def _flag(cfg: dict, on: bool) -> dict:
    return {**cfg, "answer": {**(cfg.get("answer") or {}), "general_fallback": on}}


def test_flag_off_leaves_not_found_alone(client, dev_cfg, monkeypatch):
    fake = Fake("Paris.")
    monkeypatch.setattr(api, "summary_generator", lambda: fake)
    c = client(_flag(dev_cfg, False))
    body = c.post(
        "/ask", json={"question": "What is the capital of France?"}, headers={"X-Persona": "ceo"}
    ).json()
    assert not body.get("general") and fake.prompts == []
    body = c.post("/ask", json={"question": "What time is it?"}, headers={"X-Persona": "ceo"}).json()
    assert not body.get("general")


def test_flag_on_answers_what_the_mail_does_not(client, dev_cfg, monkeypatch):
    fake = Fake("Paris.")
    monkeypatch.setattr(api, "summary_generator", lambda: fake)
    c = client(_flag(dev_cfg, True))
    body = c.post(
        "/ask", json={"question": "What is the capital of France?"}, headers={"X-Persona": "ceo"}
    ).json()
    assert body["general"] is True and body["sentences"] == [{"text": "Paris.", "sources": []}]
    assert body["sources"] == []


def test_clock_question_skips_the_search(client, dev_cfg, monkeypatch):
    fake = Fake("It is 17:05.")
    monkeypatch.setattr(api, "summary_generator", lambda: fake)
    c = client(_flag(dev_cfg, True))

    def no_search(*args):
        raise AssertionError("a time question must not search the mail")

    no_search.cache_clear = lambda: None
    monkeypatch.setattr(api, "pipeline", no_search)
    r = c.post("/ask/stream", json={"question": "What was the current time?"}, headers={"X-Persona": "ceo"})
    blocks = r.text.strip().split("\n\n")
    assert len(blocks) == 1
    body = json.loads(blocks[0].split("data: ", 1)[1])
    assert body["general"] is True and body["sentences"][0]["text"] == "It is 17:05."


def test_company_question_the_model_declines_stays_not_found(client, dev_cfg, monkeypatch):
    monkeypatch.setattr(api, "summary_generator", lambda: Fake("NOT_FOUND"))
    monkeypatch.setattr(api, "_answer_body", lambda pipe, answer: api._not_found(api.principal("ceo")))
    c = client(_flag(dev_cfg, True))
    body = c.post(
        "/ask", json={"question": "What is the Zanzibar pipeline budget?"}, headers={"X-Persona": "ceo"}
    ).json()
    assert body["found"] is False and not body.get("general")


def test_stream_says_it_falls_back_before_the_general_answer(client, dev_cfg, monkeypatch):
    monkeypatch.setattr(api, "summary_generator", lambda: Fake("Tokyo."))
    monkeypatch.setattr(api, "_answer_body", lambda pipe, answer: api._not_found(api.principal("ceo")))
    c = client(_flag(dev_cfg, True))
    q = {"question": "What is the capital of Japan?"}
    r = c.post("/ask/stream", json=q, headers={"X-Persona": "ceo"})
    events = [b.split("\n", 1)[0] for b in r.text.strip().split("\n\n")]
    assert events == ["event: front", "event: status", "event: answer"]
