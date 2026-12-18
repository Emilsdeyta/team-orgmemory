import pytest
from fastapi.testclient import TestClient

from orgmemory.app import api


@pytest.fixture()
def client(dev_cfg, monkeypatch):
    api.config.cache_clear()
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()
    monkeypatch.setattr(api, "config", lambda: dev_cfg)
    yield TestClient(api.app)
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()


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


def test_ask_returns_plan_and_timeline(client):
    body = client.post(
        "/ask", json={"question": "What is the litigation reserve?"}, headers={"X-Persona": "ceo"}
    ).json()
    assert body["plan"]["intent"] == "current" and not body["plan"]["explicit_date"]
    assert body["timeline"] and body["timeline"][-1]["is_current"]
    dates = [v["date"] for v in body["timeline"]]
    assert dates == sorted(dates)


def test_timeline_endpoint_skips_the_answerer(client):
    body = client.post(
        "/timeline", json={"question": "What is the litigation reserve?"}, headers={"X-Persona": "ceo"}
    ).json()
    assert body["found"] and "sentences" not in body and "answer" not in body["timings_ms"]
    assert body["resolution"]["current"]["doc_id"] == "toy-03"


def test_timeline_respects_access(client):
    body = client.post(
        "/timeline", json={"question": "What is the litigation reserve?"}, headers={"X-Persona": "trader"}
    ).json()
    assert not body["found"] and body["timeline"] == [] and body["scope"] == "accessible"


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] and r.json()["checks"]["pipeline"] == "ok"


def test_not_ready_when_corpus_is_missing(client, dev_cfg, monkeypatch):
    broken = {**dev_cfg, "corpus": {**dev_cfg["corpus"], "messages": "missing.jsonl"}}
    api.pipeline.cache_clear()
    monkeypatch.setattr(api, "config", lambda: broken)
    r = client.get("/ready")
    assert r.status_code == 503 and not r.json()["ready"]


def test_personas_have_banner_info(client):
    trader = next(p for p in client.get("/personas").json() if p["id"] == "trader")
    assert trader["scope"] == "accessible" and trader["restricted"]


def test_org_yaml_personas_are_used_when_config_has_none(dev_cfg, monkeypatch):
    from orgmemory.access import load_org_policy

    cfg = {k: v for k, v in dev_cfg.items() if k != "personas"}
    cfg["access"] = {**dev_cfg.get("access", {}), "org": "configs/org.yaml"}
    api.persona_specs.cache_clear()
    monkeypatch.setattr(api, "config", lambda: cfg)
    try:
        expected = set(load_org_policy("configs/org.yaml").personas)
        assert set(api.persona_specs()) == expected and expected
        pid = next(iter(expected))
        assert api.principal(pid).role == load_org_policy("configs/org.yaml").personas[pid].role
    finally:
        api.persona_specs.cache_clear()


def test_config_fills_seed_paths(monkeypatch, tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("seed: 13\nm3:\n  adapter: checkpoints/m3/seed{seed}\n", encoding="utf-8")
    monkeypatch.setenv("ORGMEMORY_CONFIG", str(cfg_file))
    api.config.cache_clear()
    try:
        assert api.config()["m3"]["adapter"] == "checkpoints/m3/seed13"
    finally:
        api.config.cache_clear()


def _events(text: str) -> list[tuple[str, dict]]:
    import json

    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_ask_stream_sends_the_versions_first_then_the_same_body_as_ask(client):
    q = {"question": "What is the litigation reserve?"}
    r = client.post("/ask/stream", json=q, headers={"X-Persona": "ceo"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    assert [e for e, _ in events] == ["front", "answer"]
    front, answer = events[0][1], events[1][1]
    assert front["found"] and "sentences" not in front and "answer" not in front["timings_ms"]
    assert front["timeline"] == answer["timeline"]
    plain = client.post("/ask", json=q, headers={"X-Persona": "ceo"}).json()
    assert answer["sentences"] == plain["sentences"] and answer["sources"] == plain["sources"]


def test_ask_stream_respects_access_and_rejects_unknown_personas(client):
    q = {"question": "What is the litigation reserve?"}
    events = _events(client.post("/ask/stream", json=q, headers={"X-Persona": "trader"}).text)
    assert all(not body["found"] and body["timeline"] == [] for _, body in events)
    assert events[-1][1]["sources"] == [] and events[-1][1]["scope"] == "accessible"
    assert client.post("/ask/stream", json=q, headers={"X-Persona": "intruder"}).status_code == 401


def test_sources_carry_a_short_excerpt(client):
    body = client.post(
        "/ask", json={"question": "What is the litigation reserve?"}, headers={"X-Persona": "ceo"}
    ).json()
    excerpts = [s["excerpt"] for s in body["sources"]] + [v["excerpt"] for v in body["timeline"]]
    assert excerpts and all(0 < len(x) <= api.EXCERPT_CHARS + 2 for x in excerpts)


def test_excerpt_cuts_at_a_word_boundary():
    text = "word " * 200
    out = api._excerpt(text)
    assert out.endswith(" …") and len(out) <= api.EXCERPT_CHARS + 2 and "  " not in out
    assert api._excerpt("  short\n text ") == "short text"


def test_about_gives_the_corpus_clock(client, dev_cfg):
    body = client.get("/about").json()
    assert body["corpus_now"] and body["corpus_now"].startswith(str(dev_cfg["corpus"]["now"])[:10])
