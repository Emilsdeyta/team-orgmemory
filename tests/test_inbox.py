"""GET /inbox, POST /inbox/digest and GET /changes on the toy corpus: only readable mail, nothing hinted."""

from datetime import date, datetime, timezone

import pytest
from fastapi.testclient import TestClient

from orgmemory.access import AccessIndex
from orgmemory.app import accounts, api, inbox
from orgmemory.graph.temporal import TemporalGraph
from orgmemory.llm import LLMError
from orgmemory.schemas import Message, Principal
from orgmemory.store import Store


@pytest.fixture()
def setup(dev_cfg, tmp_path, monkeypatch):
    monkeypatch.setenv("ORGMEMORY_SESSION_SECRET", "test-secret")
    cfg = {**dev_cfg, "auth": {**dev_cfg["auth"], "db_path": str(tmp_path / "users.db")}}
    passwords = accounts.init_db(cfg["auth"]["db_path"], cfg)
    for cached in (api.config, api.pipeline, api.persona_specs):
        cached.cache_clear()
    api.login_limiter.reset()
    monkeypatch.setattr(api, "config", lambda: cfg)
    clients = {}

    def as_user(username):
        if username not in clients:
            c = TestClient(api.app)
            assert (
                c.post("/login", json={"username": username, "password": passwords[username]}).status_code
                == 200
            )
            clients[username] = c
        return clients[username]

    yield as_user
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()


def test_inbox_defaults_to_the_latest_day_with_mail(setup):
    body = setup("mehin.haciyeva").get("/inbox").json()  # ceo@org.test: toy-01 (03-06), toy-03 (05-02)
    assert body["mailbox"] == "ceo@org.test" and body["scope"] == "all"
    assert (body["day"], body["prev_day"], body["next_day"]) == ("2000-05-02", "2000-03-06", None)
    assert [i["doc_id"] for i in body["items"]] == ["toy-03"]
    item = body["items"][0]
    assert set(item) == {"doc_id", "date", "sender", "subject", "excerpt"}
    assert item["date"].startswith("2000-05-02T14:00") and item["sender"] == "lena@org.test"
    back = setup("mehin.haciyeva").get("/inbox", params={"day": "2000-03-06"}).json()
    assert [i["doc_id"] for i in back["items"]] == ["toy-01"] and back["next_day"] == "2000-05-02"


def test_inbox_shows_only_readable_mail_and_hidden_looks_like_absent(setup):
    legal = setup("gunel.mammadova")  # legal head reading ceo@org.test: toy-01 is finance, hidden
    latest = legal.get("/inbox").json()
    assert latest["day"] == "2000-05-02" and latest["prev_day"] is None, "the hidden day is skipped"
    hidden = legal.get("/inbox", params={"day": "2000-03-06"}).json()
    absent = legal.get("/inbox", params={"day": "2000-03-07"}).json()
    assert hidden["items"] == [] and hidden["prev_day"] is None
    assert {**hidden, "day": None} == {**absent, "day": None}
    assert setup("mehin.haciyeva").get("/inbox", params={"day": "2000-03-06"}).json()["items"], (
        "the mail exists"
    )


def test_inbox_navigation_and_errors(setup):
    analyst = setup("tural.guliyev")  # mark@org.test: toy-01 (03-06), toy-02 (06-15)
    body = analyst.get("/inbox").json()
    assert (body["day"], body["prev_day"], [i["doc_id"] for i in body["items"]]) == (
        "2000-06-15",
        "2000-03-06",
        ["toy-02"],
    )
    between = analyst.get("/inbox", params={"day": "2000-04-01"}).json()
    assert (between["prev_day"], between["next_day"], between["items"]) == ("2000-03-06", "2000-06-15", [])
    assert analyst.get("/inbox", params={"day": "June"}).status_code == 422
    assert TestClient(api.app).get("/inbox").status_code == 401


def test_inbox_with_the_persona_header_uses_the_personas_address(setup):
    body = TestClient(api.app).get("/inbox", headers={"X-Persona": "analyst"}).json()
    assert body["mailbox"] == "mark@org.test" and body["items"][0]["doc_id"] == "toy-02"
    empty = TestClient(api.app).get("/inbox", headers={"X-Persona": "trader"}).json()  # tom receives nothing
    assert empty["day"] is None and empty["items"] == []


def test_account_without_a_mailbox_has_no_inbox(setup, monkeypatch):
    from orgmemory.app import auth

    cfg = api.config()
    user = auth.get_user(cfg["auth"]["db_path"], "nigar.safarova")
    conn = auth.connect(cfg["auth"]["db_path"], create=True)
    with conn:
        auth.upsert_user(conn, auth.User(**{**user.__dict__, "mailbox": None}))
    conn.close()
    assert setup("nigar.safarova").get("/inbox").status_code == 404


def test_digest_has_the_summarize_shape_with_sources(setup):
    r = setup("mehin.haciyeva").post("/inbox/digest", json={"day": "2000-05-02"})
    body = r.json()
    assert r.status_code == 200
    assert set(body) == {"title", "day", "summary", "decisions", "tasks", "parts", "sources"}
    assert body["day"] == "2000-05-02" and body["parts"] == 1
    assert body["summary"] and all(set(s) == {"text", "supported", "sources"} for s in body["summary"])
    assert {d for s in body["summary"] for d in s["sources"]} == {"toy-03"}
    assert [s["doc_id"] for s in body["sources"]] == ["toy-03"]
    latest = setup("mehin.haciyeva").post("/inbox/digest", json={}).json()
    assert latest["day"] == "2000-05-02"


def test_digest_of_hidden_mail_is_the_digest_of_nothing(setup):
    legal = setup("gunel.mammadova")
    hidden = legal.post("/inbox/digest", json={"day": "2000-03-06"}).json()
    absent = legal.post("/inbox/digest", json={"day": "2000-03-07"}).json()
    assert hidden["summary"] == hidden["sources"] == [] and hidden["parts"] == 0
    assert {**hidden, "day": None, "title": None} == {**absent, "day": None, "title": None}


def test_digest_reports_a_missing_model_as_503(setup, monkeypatch):
    class Broken:
        def generate(self, batch, max_new_tokens):
            raise LLMError("http://llm:8080 is unreachable")

    client = setup("mehin.haciyeva")
    monkeypatch.setattr(api.pipeline(), "answerer", type("A", (), {"generator": Broken()})())
    r = client.post("/inbox/digest", json={"day": "2000-05-02"})
    assert r.status_code == 503 and "8080" not in r.text


# ----------------------------------------------------------------------------- changes


def test_changes_follow_the_version_groups_and_access(setup):
    body = setup("mehin.haciyeva").get("/changes").json()  # g1: toy-01 -> toy-02
    assert body["next_before"] is None and body["scope"] == "all"
    (item,) = body["items"]
    assert set(item) == {"id", "group", "topic", "changed_at", "old", "new"}
    assert (item["old"]["doc_id"], item["new"]["doc_id"], item["group"]) == ("toy-01", "toy-02", "g1")
    assert item["topic"] == "West pipeline budget" and item["changed_at"].startswith("2000-06-15")
    assert item["old"]["excerpt"] and item["new"]["date"] == "2000-06-15"
    assert setup("tural.guliyev").get("/changes").json()["items"] == body["items"]  # analyst: participant
    for user in ("gunel.mammadova", "nigar.safarova"):  # finance mail is hidden from legal and trading
        assert setup(user).get("/changes").json() == {"items": [], "next_before": None, "scope": "accessible"}
    assert setup("mehin.haciyeva").get("/changes", params={"before": "nonsense"}).status_code == 422
    assert setup("mehin.haciyeva").get("/changes", params={"limit": 0}).status_code == 422


def _msg(doc_id, day, group, participants=("a@x",)):
    return Message(
        doc_id=doc_id,
        tenant="t",
        source="email",
        date=datetime(2001, 1, day, tzinfo=timezone.utc),
        sender=participants[0],
        recipients=tuple(participants[1:]),
        subject=f"RE: plan {group}",
        body=f"text of {doc_id}",
        thread_id=doc_id,
        group_id=group,
        split="train",
        participants=frozenset(participants),
        departments=frozenset(),
    )


def test_changes_are_paged_newest_first():
    store = Store([_msg(f"m{d}", d, "g") for d in range(1, 6)])  # four changes in one group
    readable = frozenset(store.messages)
    seen, before = [], None
    while True:
        page, before = inbox.visible_changes(store, {}, readable, 3, inbox.parse_before(before))
        seen += [(c.new, old) for c, old in page]
        if before is None:
            break
    assert seen == [("m5", "m4"), ("m4", "m3"), ("m3", "m2"), ("m2", "m1")]
    page, _ = inbox.visible_changes(store, {}, readable, 10, inbox.parse_before("2001-01-04"))
    assert [c.new for c, _ in page] == ["m3", "m2"]


def test_mined_changes_show_the_first_readable_hint_and_drop_the_rest():
    msgs = [
        _msg("old-a", 1, "g1", ("boss@x",)),
        _msg("old-b", 2, "g2", ("me@x",)),
        _msg("new", 3, "g3", ("me@x",)),
        _msg("lonely", 4, "g4", ("me@x",)),
        _msg("hidden", 1, "g5", ("boss@x",)),
    ]
    store = Store(msgs)
    store._temporal_graph = TemporalGraph(
        store, [("new", "old-a", 0.9, 0), ("new", "old-b", 0.5, 1), ("lonely", "hidden", 0.8, 0)]
    )
    cfg = {"graph": {"change_candidates": "mined.parquet"}}
    me = AccessIndex(msgs).readable(Principal("me@x", "employee"))
    page, _ = inbox.visible_changes(store, cfg, me, 10, None)
    assert [(c.new, old) for c, old in page] == [("new", "old-b")]
    everyone = frozenset(store.messages)
    page, _ = inbox.visible_changes(store, cfg, everyone, 10, None)
    assert [(c.new, old) for c, old in page] == [("lonely", "hidden"), ("new", "old-a")]


def test_inbox_day_is_a_pure_function_of_readable_mail():
    msgs = [_msg("a", 1, "g", ("x@x", "me@x")), _msg("b", 3, "g", ("y@x", "me@x"))]
    store = Store(msgs)
    out = inbox.inbox_day(store, "ME@x", frozenset({"b"}))
    assert (out.day, out.prev_day, [m.doc_id for m in out.messages]) == (date(2001, 1, 3), None, ["b"])
