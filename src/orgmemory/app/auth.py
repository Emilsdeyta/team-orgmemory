"""Demo accounts, password hashes, signed session cookies and a login rate limit (stdlib only).

Accounts live in a small SQLite file (`auth.db_path`, under the gitignored data/ folder), created and
seeded by `python -m orgmemory.app.accounts init`. Each account maps to one persona of the config
(its access level) and one mailbox address (whose inbox /inbox shows). Only scrypt hashes are stored:
"scrypt$n$r$p$salt_b64$hash_b64".

The session cookie is "<payload_b64>.<hmac_sha256_b64>" with the username, the expiry and a short
fingerprint of the password hash, so a password reset ends every open session of that user. The key
comes from ORGMEMORY_SESSION_SECRET; without it a random per-process key is used (sessions end when
the process restarts) and a warning is logged.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from orgmemory.access import PersonaSpec, load_org_policy

log = logging.getLogger("orgmemory.auth")

COOKIE = "orgmemory_session"
SESSION_HOURS = 12
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 2**14, 8, 1, 32
MAX_FAILURES, FAILURE_WINDOW_S = 5, 300

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username      TEXT PRIMARY KEY,
    display_name  TEXT NOT NULL,
    title         TEXT NOT NULL DEFAULT '',
    persona       TEXT NOT NULL,
    mailbox       TEXT,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
)
"""


# ----------------------------------------------------------------------------- passwords


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str, *, n: int = SCRYPT_N, r: int = SCRYPT_R, p: int = SCRYPT_P) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=SCRYPT_LEN)
    return f"scrypt${n}${r}${p}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        want = _unb64(digest)
        got = hashlib.scrypt(
            password.encode("utf-8"), salt=_unb64(salt), n=int(n), r=int(r), p=int(p), dklen=len(want)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, want)


# A hash of a random password: unknown usernames are checked against it, so they cost the same time.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def generate_password() -> str:
    return secrets.token_urlsafe(12)  # 16 characters, 96 bits


# ----------------------------------------------------------------------------- the user table


@dataclass(frozen=True)
class User:
    username: str
    display_name: str
    title: str
    persona: str
    mailbox: str | None
    password_hash: str

    @property
    def first_name(self) -> str:
        parts = self.display_name.split()
        return parts[0] if parts else self.username

    def public(self) -> dict:
        return {
            "username": self.username,
            "display_name": self.display_name,
            "first_name": self.first_name,
            "title": self.title,
            "persona": self.persona,
            "mailbox": self.mailbox,
        }


def connect(path: str | Path, *, create: bool = False) -> sqlite3.Connection | None:
    """An open database, or None when it does not exist and `create` is false (never makes an empty file)."""
    path = Path(path)
    if not create:
        if not path.exists():
            return None
        return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    return conn


def get_user(db_path: str | Path | None, username: str) -> User | None:
    if not db_path:
        return None
    conn = connect(db_path)
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT username, display_name, title, persona, mailbox, password_hash FROM users "
            "WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()
    except sqlite3.DatabaseError:
        return None
    finally:
        conn.close()
    return User(*row) if row else None


def first_names(db_path: str | Path | None) -> frozenset[str]:
    """First names of every account, for the small-talk check ("salam Mehin")."""
    conn = connect(db_path) if db_path else None
    if conn is None:
        return frozenset()
    try:
        rows = conn.execute("SELECT display_name FROM users").fetchall()
    except sqlite3.DatabaseError:
        return frozenset()
    finally:
        conn.close()
    return frozenset(name.split()[0] for (name,) in rows if name.split())


def upsert_user(conn: sqlite3.Connection, user: User) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO users (username, display_name, title, persona, mailbox, password_hash, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            user.username,
            user.display_name,
            user.title,
            user.persona,
            user.mailbox,
            user.password_hash,
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ),
    )


def authenticate(db_path: str | Path | None, username: str, password: str) -> User | None:
    """The user if the password matches; the same work is done for an unknown username."""
    user = get_user(db_path, username)
    ok = verify_password(password, user.password_hash if user else _DUMMY_HASH)
    return user if ok and user is not None else None


# ----------------------------------------------------------------------------- personas


def persona_specs_for(cfg: dict) -> dict[str, PersonaSpec]:
    """Inline config personas win (dev and tests); otherwise the org policy's demo personas."""
    inline = cfg.get("personas")
    if inline:
        return {
            pid: PersonaSpec(
                persona_id=pid,
                user_id=p["user_id"],
                role=p["role"],
                departments=frozenset(p.get("departments", ())),
                alias=p.get("alias", ""),
            )
            for pid, p in inline.items()
        }
    org = cfg.get("access", {}).get("org")
    return load_org_policy(org).personas if org else {}


# ----------------------------------------------------------------------------- sessions

_secret: list[bytes] = []
_secret_lock = threading.Lock()


def session_secret() -> bytes:
    env = os.environ.get("ORGMEMORY_SESSION_SECRET")
    if env:
        return env.encode("utf-8")
    with _secret_lock:
        if not _secret:
            log.warning(
                "ORGMEMORY_SESSION_SECRET is not set: using a random key, sessions end when the process stops"
            )
            _secret.append(secrets.token_bytes(32))
        return _secret[0]


def _fingerprint(password_hash: str) -> str:
    return hashlib.sha256(password_hash.encode("utf-8")).hexdigest()[:16]


def _sign(payload: bytes) -> str:
    return _b64(hmac.new(session_secret(), payload, hashlib.sha256).digest())


def make_session(user: User, hours: float = SESSION_HOURS, now: float | None = None) -> str:
    exp = int((time.time() if now is None else now) + hours * 3600)
    payload = json.dumps(
        {"u": user.username, "exp": exp, "v": _fingerprint(user.password_hash)}, separators=(",", ":")
    ).encode("utf-8")
    return f"{_b64(payload)}.{_sign(payload)}"


def read_session(token: str | None, now: float | None = None) -> tuple[str, str] | None:
    """(username, password fingerprint) of a valid, unexpired token; None for anything else."""
    if not token or token.count(".") != 1:
        return None
    body, sig = token.split(".")
    try:
        payload = _unb64(body)
    except ValueError:
        return None
    if not hmac.compare_digest(sig, _sign(payload)):
        return None
    try:
        data = json.loads(payload)
        username, exp, fp = str(data["u"]), int(data["exp"]), str(data["v"])
    except (ValueError, KeyError, TypeError):
        return None
    if exp <= (time.time() if now is None else now):
        return None
    return username, fp


def session_user(db_path: str | Path | None, token: str | None) -> User | None:
    found = read_session(token)
    if found is None:
        return None
    user = get_user(db_path, found[0])
    if user is None or not hmac.compare_digest(found[1], _fingerprint(user.password_hash)):
        return None  # deleted, or the password was reset after the cookie was issued
    return user


# ----------------------------------------------------------------------------- rate limit


class LoginLimiter:
    """At most `max_failures` failed logins per username in `window_s` seconds (in memory, per process)."""

    def __init__(self, max_failures: int = MAX_FAILURES, window_s: float = FAILURE_WINDOW_S) -> None:
        self.max_failures, self.window_s = max_failures, window_s
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> deque[float]:
        q = self._failures.setdefault(key, deque())
        while q and q[0] <= now - self.window_s:
            q.popleft()
        return q

    def blocked(self, username: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            return len(self._recent(username.strip().lower(), now)) >= self.max_failures

    def failed(self, username: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            if len(self._failures) > 10_000:  # many usernames tried: drop the ones with no recent failure
                for key in [k for k, q in self._failures.items() if not q or q[-1] <= now - self.window_s]:
                    del self._failures[key]
            self._recent(username.strip().lower(), now).append(now)

    def succeeded(self, username: str) -> None:
        with self._lock:
            self._failures.pop(username.strip().lower(), None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
