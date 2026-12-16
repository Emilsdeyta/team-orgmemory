"""POST /summarize (#25): the summary check, the extracted items and the HTTP behaviour."""

import logging

import pytest
from fastapi.testclient import TestClient

from orgmemory.app import api
from orgmemory.app import summarize as sm
from orgmemory.llm import LLMError
from orgmemory.summarize.m3 import ExtractiveGenerator
from orgmemory.summarize.prompt import SYSTEM_SUMMARY

MEETING = (
    "Anna opened the meeting on the depot budget. The council approved the depot budget of $40,000. "
    "Should we agree on the paint colour? The depot sign was not approved. They agreed they can't decide. "
    "Mark will send the revised contract to Lena. Thanks everyone for coming today."
)


class FakeM3:
    def __init__(self, reply="The council approved the depot budget of $40,000.", error=None):
        self.reply, self.error, self.prompts = reply, error, []

    def generate(self, batch, max_new_tokens):
        if self.error:
            raise self.error
        self.prompts += batch
        return [self.reply for _ in batch]


@pytest.fixture()
def client(dev_cfg, monkeypatch):
    for cached in (api.config, api.pipeline, api.persona_specs):
        cached.cache_clear()
    monkeypatch.setattr(api, "config", lambda: dev_cfg)
    yield TestClient(api.app)
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()


def post(client, text=MEETING, persona="ceo", **body):
    return client.post("/summarize", json={"text": text, **body}, headers={"X-Persona": persona})


def test_m3_gets_the_prompt_it_was_trained_on():
    m3 = FakeM3()
    out = sm.summarize_text(MEETING, m3)
    assert [m["role"] for m in m3.prompts[0]] == ["system", "user"]
    assert m3.prompts[0][0]["content"] == SYSTEM_SUMMARY
    assert out["summary"] == [{"text": m3.reply, "supported": True}]


def test_sentences_the_text_does_not_hold_are_flagged():
    m3 = FakeM3("The council approved the depot budget of $90,000. Aliens bought seven zebras yesterday.")
    flags = [s["supported"] for s in sm.summarize_text(MEETING, m3)["summary"]]
    assert flags == [False, False], "a wrong number and an invented sentence"


def test_decisions_and_tasks_are_sentences_of_the_text():
    out = sm.summarize_text(MEETING, FakeM3())
    assert out["decisions"] == ["The council approved the depot budget of $40,000."]
    assert out["tasks"] == ["Mark will send the revised contract to Lena."]


def test_long_text_is_summarised_in_parts_and_nothing_is_lost():
    text = " ".join(f"Item {i} is about topic{i} and its cost." for i in range(400))
    parts = sm.split_parts(text, max_words=500)
    assert len(parts) == 7 and all(len(p.split()) <= 500 for p in parts)
    assert " ".join(parts).split() == text.split()
    m3 = FakeM3()
    assert sm.summarize_text(text, m3)["parts"] == len(m3.prompts) == 4


def test_text_without_punctuation_is_still_cut():
    parts = sm.split_parts("word " * 2500, max_words=1000)
    assert [len(p.split()) for p in parts] == [1000, 1000, 500]


def test_without_a_model_the_opening_sentences_are_returned():
    out = sm.summarize_text(MEETING, ExtractiveGenerator())
    assert [s["text"] for s in out["summary"]] == sm.sentences(MEETING)[:3]


def test_endpoint_on_the_toy_config(client):
    r = post(client, title="Council")
    body = r.json()
    assert r.status_code == 200 and body["title"] == "Council" and body["parts"] == 1
    assert body["summary"] and body["decisions"] and body["tasks"]


def test_endpoint_reuses_the_answerers_model(client, monkeypatch):
    m3 = FakeM3()
    monkeypatch.setattr(api.pipeline(), "answerer", type("A", (), {"generator": m3})())
    assert post(client).json()["summary"][0]["text"] == m3.reply and len(m3.prompts) == 1


def test_model_failure_is_503_without_details(client, monkeypatch):
    broken = FakeM3(error=LLMError("http://llm:8080 is unreachable"))
    monkeypatch.setattr(api.pipeline(), "answerer", type("A", (), {"generator": broken})())
    r = post(client)
    assert r.status_code == 503 and "8080" not in r.text


def test_bad_requests_are_rejected(client):
    assert post(client, persona="intruder").status_code == 401
    assert post(client, text="").status_code == 422
    assert post(client, text="  \n ").status_code == 422
    assert post(client, text="x" * (sm.MAX_CHARS + 1)).status_code == 422


def test_audit_event_has_no_text(client, caplog):
    with caplog.at_level(logging.INFO, logger="orgmemory.audit"):
        post(client)
    event = caplog.records[-1].getMessage()
    assert '"endpoint": "summarize"' in event and "depot" not in event
