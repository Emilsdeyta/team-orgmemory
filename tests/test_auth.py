"""Login, session cookie, rate limit, the persona-header switch and the accounts CLI."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from orgmemory.app import accounts, api, auth
from orgmemory.utils.config import load_config

QUESTION = {"question": "What is the litigation reserve?"}


def _cfg(dev_cfg, tmp_path, **auth_overrides):
    return {**dev_cfg, "auth": {**dev_cfg["auth"], "db_path": str(tmp_path / "users.db"), **auth_overrides}}


@pytest.fixture()
def setup(dev_cfg, tmp_path, monkeypatch):
    """(client, cfg, {username: password}) on the toy corpus with the five seed accounts."""
    monkeypatch.setenv("ORGMEMORY_SESSION_SECRET", "test-secret")
    monkeypatch.delenv("ORGMEMORY_ALLOW_PERSONA_HEADER", raising=False)
    cfg = _cfg(dev_cfg, tmp_path)
    passwords = accounts.init_db(cfg["auth"]["db_path"], cfg)
    for cached in (api.config, api.pipeline, api.persona_specs):
        cached.cache_clear()
    api.login_limiter.reset()
    monkeypatch.setattr(api, "config", lambda: cfg)
    yield TestClient(api.app), cfg, passwords
    api.pipeline.cache_clear()
    api.persona_specs.cache_clear()
    api.login_limiter.reset()


def login(client, username, password):
    return client.post("/login", json={"username": username, "password": password})


def test_password_hash_format_and_check():
    stored = auth.hash_password("correct horse")
    assert stored.startswith("scrypt$16384$8$1$") and len(stored.split("$")) == 6
    assert auth.verify_password("correct horse", stored)
    assert not auth.verify_password("wrong horse", stored)
    assert not auth.verify_password("correct horse", "plain$text")
    assert auth.hash_password("correct horse") != stored, "a random salt per hash"


def test_login_sets_a_signed_httponly_cookie_and_me_returns_the_account(setup):
    client, _, passwords = setup
    r = login(client, "mehin.haciyeva", passwords["mehin.haciyeva"])
    assert r.status_code == 200
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "max-age=43200" in cookie
    me = client.get("/me").json()
    assert me == {
        "username": "mehin.haciyeva",
        "display_name": "Mehin Hacıyeva",
        "first_name": "Mehin",
        "title": "Baş icraçı direktor (CEO)",
        "persona": "ceo",
        "mailbox": "ceo@org.test",
        "role": "executive",
        "scope": "all",
    }
    assert r.json() == me
    body = client.post("/ask", json=QUESTION).json()
    assert body["found"] and body["sources"][0]["doc_id"] == "toy-03"


def test_username_is_case_insensitive(setup):
    client, _, passwords = setup
    assert login(client, " Mehin.Haciyeva ", passwords["mehin.haciyeva"]).status_code == 200


def test_wrong_password_and_unknown_user_get_the_same_answer(setup):
    client, _, passwords = setup
    wrong = login(client, "mehin.haciyeva", "not-the-password")
    unknown = login(client, "nobody.here", passwords["mehin.haciyeva"])
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json() == {"detail": api.BAD_LOGIN}
    assert "set-cookie" not in wrong.headers
    assert client.get("/me").status_code == 401


def test_five_failures_lock_the_username(setup):
    client, _, passwords = setup
    for _ in range(auth.MAX_FAILURES):
        assert login(client, "nigar.safarova", "guess").status_code == 401
    assert login(client, "nigar.safarova", passwords["nigar.safarova"]).status_code == 429
    assert login(client, "mehin.haciyeva", passwords["mehin.haciyeva"]).status_code == 200, "per username"
    for _ in range(auth.MAX_FAILURES):
        login(client, "ghost", "guess")
    assert login(client, "ghost", "guess").status_code == 429, "unknown names are limited alike"


def test_limiter_forgets_old_failures():
    limiter = auth.LoginLimiter(max_failures=2, window_s=10)
    limiter.failed("a", now=0)
    limiter.failed("a", now=1)
    assert limiter.blocked("a", now=5) and not limiter.blocked("a", now=11)


def test_tampered_or_expired_cookies_are_rejected(setup):
    client, cfg, passwords = setup
    login(client, "nigar.safarova", passwords["nigar.safarova"])
    token = client.cookies.get(auth.COOKIE)
    assert client.get("/me").json()["username"] == "nigar.safarova"

    body, sig = token.split(".")
    payload = auth._unb64(body).replace(b"nigar.safarova", b"mehin.haciyeva")
    for forged in (f"{auth._b64(payload)}.{sig}", f"{body}.{sig[:-2]}AA", body, "", "a.b.c"):
        client.cookies.clear()
        client.cookies.set(auth.COOKIE, forged)
        assert client.get("/me").status_code == 401
        assert client.post("/ask", json=QUESTION).status_code == 401

    user = auth.get_user(cfg["auth"]["db_path"], "nigar.safarova")
    client.cookies.clear()
    client.cookies.set(auth.COOKIE, auth.make_session(user, hours=1, now=0))
    assert client.get("/me").status_code == 401, "expired"


def test_a_cookie_signed_with_another_key_is_rejected(setup, monkeypatch):
    client, _, passwords = setup
    login(client, "nigar.safarova", passwords["nigar.safarova"])
    monkeypatch.setenv("ORGMEMORY_SESSION_SECRET", "another-secret")
    assert client.get("/me").status_code == 401


def test_password_reset_ends_open_sessions(setup):
    client, cfg, passwords = setup
    login(client, "tural.guliyev", passwords["tural.guliyev"])
    assert client.get("/me").status_code == 200
    new = accounts.reset_password(cfg["auth"]["db_path"], "tural.guliyev")
    assert client.get("/me").status_code == 401
    assert login(client, "tural.guliyev", passwords["tural.guliyev"]).status_code == 401
    assert login(client, "tural.guliyev", new).status_code == 200


def test_logout_clears_the_cookie(setup):
    client, _, passwords = setup
    login(client, "mehin.haciyeva", passwords["mehin.haciyeva"])
    r = client.post("/logout")
    assert r.status_code == 200 and auth.COOKIE in r.headers["set-cookie"]
    assert client.get("/me").status_code == 401


def test_the_cookie_decides_before_the_header(setup):
    client, _, passwords = setup
    login(client, "nigar.safarova", passwords["nigar.safarova"])  # trader: no legal mail
    body = client.post("/ask", json=QUESTION, headers={"X-Persona": "ceo"}).json()
    assert not body["found"] and body["scope"] == "accessible"


def test_persona_header_is_refused_when_the_config_turns_it_off(dev_cfg, tmp_path, monkeypatch):
    cfg = _cfg(dev_cfg, tmp_path, allow_persona_header=False)
    passwords = accounts.init_db(cfg["auth"]["db_path"], cfg)
    monkeypatch.delenv("ORGMEMORY_ALLOW_PERSONA_HEADER", raising=False)
    for cached in (api.pipeline, api.persona_specs):
        cached.cache_clear()
    api.login_limiter.reset()
    monkeypatch.setattr(api, "config", lambda: cfg)
    client = TestClient(api.app)
    try:
        for path, body in (("/ask", QUESTION), ("/timeline", QUESTION), ("/summarize", {"text": "Hi."})):
            r = client.post(path, json=body, headers={"X-Persona": "ceo"})
            assert r.status_code == 401 and r.json()["detail"] == api.NOT_LOGGED_IN
        assert client.get("/inbox", headers={"X-Persona": "ceo"}).status_code == 401
        assert client.get("/changes", headers={"X-Persona": "ceo"}).status_code == 401
        monkeypatch.setenv("ORGMEMORY_ALLOW_PERSONA_HEADER", "1")
        assert client.post("/ask", json=QUESTION, headers={"X-Persona": "ceo"}).json()["found"]
        monkeypatch.delenv("ORGMEMORY_ALLOW_PERSONA_HEADER")
        login(client, "mehin.haciyeva", passwords["mehin.haciyeva"])
        assert client.post("/ask", json=QUESTION).json()["found"]
        assert client.get("/personas").status_code == 200
    finally:
        api.pipeline.cache_clear()
        api.persona_specs.cache_clear()


def test_real_config_turns_the_header_off():
    assert load_config("configs/default.yaml")["auth"]["allow_persona_header"] is False
    assert load_config("configs/dev.yaml")["auth"]["allow_persona_header"] is True


# ----------------------------------------------------------------------------- accounts CLI


def test_init_is_idempotent_and_stores_no_plain_text(dev_cfg, tmp_path):
    db = tmp_path / "u.db"
    cfg = _cfg(dev_cfg, tmp_path)
    first = accounts.init_db(db, cfg)
    assert set(first) == {s.username for s in accounts.SEED_USERS}
    assert accounts.init_db(db, cfg) == {}, "existing users are kept"
    raw = db.read_bytes()
    assert not any(p.encode() in raw for p in first.values())
    rows = (
        sqlite3.connect(db).execute("SELECT username, persona, mailbox, password_hash FROM users").fetchall()
    )
    assert len(rows) == 5 and all(h.startswith("scrypt$") for *_, h in rows)
    assert dict((u, m) for u, _, m, _ in rows)["nigar.safarova"] == "desk@org.test"
    again = accounts.init_db(db, cfg, force=True)
    assert set(again) == set(first) and again != first


def test_init_refuses_personas_the_config_does_not_have(tmp_path):
    cfg = load_config("configs/default.yaml")  # org.yaml personas: there is no "finance"
    with pytest.raises(accounts.SetupError, match="reshad.aliyev"):
        accounts.init_db(tmp_path / "u.db", cfg)
    assert not (tmp_path / "u.db").exists()
    made = accounts.init_db(
        tmp_path / "u.db",
        cfg,
        personas={"reshad.aliyev": "trading_head"},
        mailboxes={"mehin.haciyeva": "Someone@Example.com"},
    )
    assert len(made) == 5
    assert auth.get_user(tmp_path / "u.db", "mehin.haciyeva").mailbox == "someone@example.com"
    assert auth.get_user(tmp_path / "u.db", "nigar.safarova").mailbox is None, "no guessed address"


def test_cli_prints_passwords_once(dev_cfg, tmp_path, capsys):
    db = str(tmp_path / "u.db")
    assert accounts.main(["--config", "configs/dev.yaml", "--db", db, "init"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()[1:]
    users = dict(line.split("\t") for line in lines)
    assert set(users) == {s.username for s in accounts.SEED_USERS}
    assert auth.authenticate(db, "gunel.mammadova", users["gunel.mammadova"]) is not None
    assert accounts.main(["--config", "configs/dev.yaml", "--db", db, "init"]) == 0
    assert "\t" not in capsys.readouterr().out, "no password on a second run"
    assert (
        accounts.main(["--config", "configs/dev.yaml", "--db", db, "reset-password", "gunel.mammadova"]) == 0
    )
    user, password = capsys.readouterr().out.strip().split("\t")
    assert auth.authenticate(db, user, password) is not None
    assert accounts.main(["--config", "configs/dev.yaml", "--db", db, "init", "--mailbox", "x"]) == 2
