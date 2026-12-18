"""Create and seed the demo accounts database; passwords are printed once, never stored in plain text.

    python -m orgmemory.app.accounts init --config configs/dev.yaml
    python -m orgmemory.app.accounts init --db data/users.db \
        --persona reshad.aliyev=ID --mailbox mehin.haciyeva=ADDRESS ...
    python -m orgmemory.app.accounts reset-password mehin.haciyeva --config configs/dev.yaml
    python -m orgmemory.app.accounts list --config configs/dev.yaml

The database path defaults to the config's `auth.db_path`. Every seeded persona id must exist in the
config's personas (inline `personas`, or `access.org`); a missing one stops `init` with a message
instead of a guess (override with --persona USER=ID). Mailboxes come from --mailbox USER=ADDRESS or the
config's `auth.seed_mailboxes`; a user without one has no /inbox. `init` keeps existing users unless
--force is given.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from orgmemory.app.auth import (
    User,
    connect,
    generate_password,
    get_user,
    hash_password,
    persona_specs_for,
    upsert_user,
)
from orgmemory.utils.config import load_config


@dataclass(frozen=True)
class Seed:
    username: str
    display_name: str
    title: str
    persona: str


SEED_USERS = (
    Seed("mehin.haciyeva", "Mehin Hacıyeva", "Baş icraçı direktor (CEO)", "ceo"),
    Seed("reshad.aliyev", "Rəşad Əliyev", "Maliyyə direktoru", "finance"),
    Seed("gunel.mammadova", "Günel Məmmədova", "Hüquq şöbəsinin rəhbəri", "legal"),
    Seed("tural.guliyev", "Tural Quliyev", "Maliyyə analitiki", "analyst"),
    Seed("nigar.safarova", "Nigar Səfərova", "Treyder", "trader"),
)


class SetupError(ValueError):
    """The seed does not fit the config; the message says what to pass."""


def _pairs(values: list[str] | None, flag: str) -> dict[str, str]:
    out = {}
    for value in values or ():
        user, sep, target = value.partition("=")
        if not sep or not user.strip() or not target.strip():
            raise SetupError(f"{flag} expects USER=VALUE, got {value!r}")
        out[user.strip().lower()] = target.strip()
    return out


def init_db(
    db_path: str | Path,
    cfg: dict,
    *,
    personas: dict[str, str] | None = None,
    mailboxes: dict[str, str] | None = None,
    force: bool = False,
    seeds: tuple[Seed, ...] = SEED_USERS,
) -> dict[str, str]:
    """Create the table and add the seed users; returns {username: new plain-text password}."""
    personas = {**{s.username: s.persona for s in seeds}, **(personas or {})}
    known = persona_specs_for(cfg)
    missing = {u: p for u, p in personas.items() if p not in known}
    if missing:
        listed = ", ".join(f"{u} -> {p!r}" for u, p in missing.items())
        raise SetupError(
            f"persona id(s) not in this config: {listed}. Available: {', '.join(sorted(known)) or 'none'}. "
            "Pass --persona USER=ID to choose one."
        )
    seeded = {s.username for s in seeds}
    mailboxes = {**(cfg.get("auth", {}).get("seed_mailboxes") or {}), **(mailboxes or {})}
    unknown = (set(mailboxes) | set(personas)) - seeded
    if unknown:
        raise SetupError(f"not a seed user: {', '.join(sorted(unknown))}")
    conn = connect(db_path, create=True)
    assert conn is not None
    passwords: dict[str, str] = {}
    try:
        with conn:
            for s in seeds:
                if not force and get_user(db_path, s.username) is not None:
                    continue
                password = generate_password()
                mailbox = mailboxes.get(s.username)
                upsert_user(
                    conn,
                    User(
                        username=s.username,
                        display_name=s.display_name,
                        title=s.title,
                        persona=personas[s.username],
                        mailbox=mailbox.strip().lower() if mailbox else None,
                        password_hash=hash_password(password),
                    ),
                )
                passwords[s.username] = password
    finally:
        conn.close()
    return passwords


def reset_password(db_path: str | Path, username: str) -> str:
    user = get_user(db_path, username)
    if user is None:
        raise SetupError(f"no such user: {username}")
    password = generate_password()
    conn = connect(db_path, create=True)
    assert conn is not None
    try:
        with conn:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE username = ?",
                (hash_password(password), user.username),
            )
    finally:
        conn.close()
    return password


def list_users(db_path: str | Path) -> list[dict]:
    conn = connect(db_path)
    if conn is None:
        return []
    try:
        rows = conn.execute("SELECT username FROM users ORDER BY username").fetchall()
    finally:
        conn.close()
    return [get_user(db_path, u).public() for (u,) in rows]  # type: ignore[union-attr]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orgmemory.app.accounts", description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None, help="experiment config (default: configs/default.yaml)")
    ap.add_argument("--db", default=None, help="SQLite file (default: the config's auth.db_path)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    init = sub.add_parser("init", help="create the table and seed the demo users")
    init.add_argument("--persona", action="append", metavar="USER=ID", help="persona id for a seed user")
    init.add_argument("--mailbox", action="append", metavar="USER=ADDRESS", help="mailbox of a seed user")
    init.add_argument("--force", action="store_true", help="replace existing seed users (new passwords)")
    reset = sub.add_parser("reset-password", help="give a user a new random password")
    reset.add_argument("username")
    sub.add_parser("list", help="show the accounts (no hashes)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # display names have Azerbaijani letters; cp1252 has none
        sys.stdout.reconfigure(errors="replace")

    cfg = load_config(args.config)
    db = args.db or cfg.get("auth", {}).get("db_path")
    if not db:
        print("no --db and no auth.db_path in the config", file=sys.stderr)
        return 2
    try:
        if args.cmd == "init":
            made = init_db(
                db,
                cfg,
                personas=_pairs(args.persona, "--persona"),
                mailboxes=_pairs(args.mailbox, "--mailbox"),
                force=args.force,
            )
            note = "" if made else " (all exist; --force replaces them)"
            print(f"{db}: {len(made)} account(s) created{note}")
            for username, password in made.items():
                print(f"{username}\t{password}")
        elif args.cmd == "reset-password":
            print(f"{args.username}\t{reset_password(db, args.username)}")
        else:
            for u in list_users(db):
                print(f"{u['username']}\t{u['persona']}\t{u['mailbox'] or '-'}\t{u['display_name']}")
    except SetupError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
