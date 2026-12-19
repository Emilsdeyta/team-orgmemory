"""HTTP API behind the PWA. Owner: Product (role D).

    ORGMEMORY_CONFIG=configs/dev.yaml uvicorn orgmemory.app.api:app

The caller is the account of the session cookie (POST /login, app/auth.py): each account maps to one
persona (inline `personas` in the config for dev/tests, or the personas in `access.org`) and one
mailbox. The `X-Persona` header is accepted only where `auth.allow_persona_header` is true (dev and
tests) or ORGMEMORY_ALLOW_PERSONA_HEADER=1 (the CPU benchmark). Everything after the Principal is the same.

    POST /login     {username, password} -> session cookie (HttpOnly, SameSite=Lax, 12 h)
    POST /logout    clears the cookie
    GET  /me        the logged-in account
    GET  /health    the process is up
    GET  /ready     the corpus, indexes and models the config names are loaded (503 until then)
    GET  /personas  persona switcher entries (#35)
    POST /ask       answer with citations, the plan and the version timeline (#7)
    POST /timeline  sources and versions only, no answerer: fast first paint (#34)
    POST /summarize summary, decisions and tasks of an uploaded text (#25, app/summarize.py)
    GET  /inbox     mail addressed to the account's mailbox on one day (app/inbox.py)
    POST /inbox/digest  the /summarize body over one day of that inbox
    GET  /changes   change announcements with their earlier version, newest first, paged

A greeting, a thank-you, "who am I", "what can I see" or "what can you do" sent to /ask is answered
without a search (app/smalltalk.py); the UI words the reply from the account. A short follow-up such as
"and when did it change?" is searched together with the previous question of the conversation, which
the browser sends as `context` (app/followup.py). Answers are kept in a small in-memory cache per
principal and question, so asking the same thing again is instant and never crosses personas.

With `answer.general_fallback` on (the live product, never the evaluation), a question the mail does not
answer goes to the model once more for a general-knowledge reply, labelled as such (app/general.py).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orgmemory import __version__
from orgmemory.access import PersonaSpec, access_scope
from orgmemory.app import auth
from orgmemory.app.followup import followup
from orgmemory.app.general import general_answer, is_clock_question
from orgmemory.app.inbox import digest_text, inbox_day, parse_before, visible_changes
from orgmemory.app.smalltalk import MAX_CHARS as SMALLTALK_MAX_CHARS
from orgmemory.app.smalltalk import smalltalk
from orgmemory.app.summarize import make_router, summarize_text
from orgmemory.graph.temporal import _SUBJECT_PREFIX
from orgmemory.llm import LLMError
from orgmemory.pipeline import Pipeline, build_pipeline
from orgmemory.schemas import Answer, Candidate, Message, Principal
from orgmemory.summarize import cite
from orgmemory.summarize.m3 import Generator, make_generator
from orgmemory.utils.config import for_seed, load_config

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="OrgMemory", version=__version__)
audit_log = logging.getLogger("orgmemory.audit")


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # earlier questions of the same conversation, oldest first; only a short follow-up uses the last one
    context: list[str] | None = Field(default=None, max_length=5)


@lru_cache(maxsize=1)
def config() -> dict:
    """The config with "{seed}" paths filled with its own `seed`: the API serves one trained seed."""
    cfg = load_config(os.environ.get("ORGMEMORY_CONFIG", "configs/dev.yaml"))
    return for_seed(cfg, int(cfg.get("seed", 42)))


_PIPELINE: list[Pipeline] = []
_PIPELINE_LOCK = threading.Lock()


def pipeline() -> Pipeline:
    """Built once. The lock matters: requests that arrive while the indexes load would otherwise each
    build their own pipeline and slow every one of them down."""
    if not _PIPELINE:
        with _PIPELINE_LOCK:
            if not _PIPELINE:
                built = build_pipeline(config(), audit=lambda event: audit_log.info(json.dumps(event)))
                _PIPELINE.append(built)
    return _PIPELINE[0]


def _clear_pipeline() -> None:
    _PIPELINE.clear()
    answer_cache.clear()


pipeline.cache_clear = _clear_pipeline  # type: ignore[attr-defined]  # same reset as the other cached loaders


class AnswerCache:
    """Answer bodies by (principal, question). The corpus does not change while the server runs, so an
    entry stays valid; the principal is part of the key, so one persona never sees another's answer."""

    def __init__(self, size: int = 256) -> None:
        self.size = size
        self._items: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(who: Principal, question: str) -> tuple:
        return (who, " ".join(question.lower().split()).rstrip("?.! "))

    def get(self, who: Principal, question: str) -> dict | None:
        with self._lock:
            k = self.key(who, question)
            if k not in self._items:
                return None
            self._items.move_to_end(k)
            return self._items[k]

    def put(self, who: Principal, question: str, body: dict) -> None:
        with self._lock:
            self._items[self.key(who, question)] = body
            self._items.move_to_end(self.key(who, question))
            while len(self._items) > self.size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


answer_cache = AnswerCache()


@lru_cache(maxsize=1)
def persona_specs() -> dict[str, PersonaSpec]:
    """Inline config personas win (dev and tests); otherwise the org policy's demo personas."""
    return auth.persona_specs_for(config())


def principal(persona: str | None) -> Principal:
    spec = persona_specs().get(persona or "")
    if spec is None:
        raise HTTPException(status_code=401, detail="unknown persona")
    return spec.to_principal()


# ----------------------------------------------------------------------------- who is calling

login_limiter = auth.LoginLimiter()
NOT_LOGGED_IN = "not logged in"
BAD_LOGIN = "wrong username or password"


def auth_config() -> dict:
    return config().get("auth") or {}


def persona_header_allowed() -> bool:
    env = os.environ.get("ORGMEMORY_ALLOW_PERSONA_HEADER", "").strip().lower()
    return env in {"1", "true", "yes"} or bool(auth_config().get("allow_persona_header", False))


@dataclass(frozen=True)
class Caller:
    principal: Principal
    persona: str
    mailbox: str | None
    user: auth.User | None = None  # None: identified by the X-Persona header (dev and tests only)


def caller(request: Request, x_persona: str | None = Header(default=None)) -> Caller:
    """The session cookie first; the X-Persona header only where the config allows it."""
    user = auth.session_user(auth_config().get("db_path"), request.cookies.get(auth.COOKIE))
    if user is not None:
        spec = persona_specs().get(user.persona)
        if spec is None:
            raise HTTPException(status_code=401, detail="unknown persona")
        return Caller(spec.to_principal(), user.persona, user.mailbox, user)
    if x_persona is not None and persona_header_allowed():
        who = principal(x_persona)
        return Caller(who, x_persona, who.user_id)  # a persona's own address is its mailbox
    raise HTTPException(status_code=401, detail=NOT_LOGGED_IN)


def current_principal(request: Request, x_persona: str | None = Header(default=None)) -> Principal:
    return caller(request, x_persona).principal


AsCaller = Annotated[Caller, Depends(caller)]
AsPrincipal = Annotated[Principal, Depends(current_principal)]


def _audit(event: dict) -> None:
    if config().get("access", {}).get("audit", True):
        audit_log.info(json.dumps(event))


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


def _me_body(user: auth.User) -> dict:
    spec = persona_specs()[user.persona]
    return {**user.public(), "role": spec.role, "scope": spec.scope}


@app.post("/login")
def login(body: LoginIn, request: Request, response: Response) -> dict:
    """One error text for an unknown user and a wrong password; 5 failures per username in 5 min lock it."""
    name = body.username.strip().lower()
    if login_limiter.blocked(name):
        raise HTTPException(status_code=429, detail="too many failed attempts; try again in a few minutes")
    user = auth.authenticate(auth_config().get("db_path"), name, body.password)
    if user is None or user.persona not in persona_specs():
        login_limiter.failed(name)
        _audit({"endpoint": "login", "ok": False})
        raise HTTPException(status_code=401, detail=BAD_LOGIN)
    login_limiter.succeeded(name)
    hours = float(auth_config().get("session_hours", auth.SESSION_HOURS))
    response.set_cookie(
        auth.COOKIE,
        auth.make_session(user, hours),
        max_age=int(hours * 3600),
        httponly=True,
        samesite="lax",
        secure=bool(auth_config().get("cookie_secure")) or request.url.scheme == "https",
        path="/",
    )
    role = persona_specs()[user.persona].role
    _audit({"endpoint": "login", "ok": True, "user": user.username, "role": role})
    return _me_body(user)


@app.post("/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(auth.COOKIE, path="/", httponly=True, samesite="lax")
    return {"ok": True}


@app.get("/me")
def me(request: Request) -> dict:
    user = auth.session_user(auth_config().get("db_path"), request.cookies.get(auth.COOKIE))
    if user is None or user.persona not in persona_specs():
        raise HTTPException(status_code=401, detail=NOT_LOGGED_IN)
    return _me_body(user)


def _source(pipe: Pipeline, c: Candidate | None) -> dict | None:
    if c is None:
        return None
    m = pipe.store.messages[c.doc_id]
    return {
        "doc_id": m.doc_id,
        "date": m.date.date().isoformat(),
        "sender": m.sender,
        "subject": m.subject,
        "excerpt": _excerpt(m.body),
    }


EXCERPT_CHARS = 320


def _excerpt(body: str) -> str:
    """The start of the cleaned body, so the UI can show the evidence next to the answer."""
    text = " ".join(body.split())
    if len(text) <= EXCERPT_CHARS:
        return text
    cut = text[:EXCERPT_CHARS].rsplit(" ", 1)[0]
    return cut + " …"


def _plan(answer: Answer) -> dict | None:
    plan = answer.plan
    if plan is None:
        return None
    return {
        "window": [plan.window.start.isoformat(), plan.window.end.isoformat()],
        "intent": plan.intent,
        "explicit_date": plan.explicit_date,
    }


def _timeline(pipe: Pipeline, answer: Answer) -> list[dict]:
    """Versions oldest first; the UI marks the one valid at the asked time and the latest one."""
    res = answer.resolution
    if res is None:
        return []
    as_of = res.as_of.doc_id if res.as_of else None
    current = res.current.doc_id if res.current else None
    versions = sorted({c.doc_id: c for c in res.timeline}.values(), key=lambda c: c.date)
    return [
        {**_source(pipe, c), "is_as_of": c.doc_id == as_of, "is_current": c.doc_id == current}
        for c in versions
    ]


def _resolution(pipe: Pipeline, answer: Answer) -> dict | None:
    res = answer.resolution
    if res is None:
        return None
    return {"as_of": _source(pipe, res.as_of), "current": _source(pipe, res.current), "changed": res.changed}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/about")
def about() -> dict:
    """What the UI shows in its header: the corpus clock ("now" for "current" questions) and tenant."""
    corpus = config().get("corpus", {})
    now = corpus.get("now")
    return {
        "version": __version__,
        "tenant": corpus.get("tenant"),
        "corpus_now": now.isoformat() if hasattr(now, "isoformat") else now,
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(
        WEB_DIR / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"}
    )


@app.get("/manifest.webmanifest", include_in_schema=False)
def web_manifest() -> FileResponse:
    return FileResponse(
        WEB_DIR / "manifest.webmanifest", media_type="application/manifest+json"
    )


@app.get("/sw.js", include_in_schema=False)
def service_worker() -> FileResponse:
    return FileResponse(
        WEB_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
    )


@app.get("/ready")
def ready(response: Response) -> dict:
    checks: dict[str, str] = {}
    try:
        n = len(pipeline().store)
        checks["pipeline"] = "ok"
        checks["messages"] = str(n)
    except Exception as e:  # noqa: BLE001 - any load failure means "not ready", reported by type
        checks["pipeline"] = f"{type(e).__name__}: {e}"
    try:
        checks["personas"] = str(len(persona_specs()))
    except Exception as e:  # noqa: BLE001
        checks["personas"] = f"{type(e).__name__}: {e}"
    ok = checks["pipeline"] == "ok" and checks["personas"].isdigit() and checks["personas"] != "0"
    if not ok:
        response.status_code = 503
    return {"ready": ok, "checks": checks, "stages": pipeline().names if ok else {}}


@app.get("/personas")
def personas() -> list[dict]:
    return [spec.banner_info() for spec in persona_specs().values()]


def _about(who: Principal) -> dict:
    return {"role": who.role, "departments": sorted(who.departments)}


def _smalltalk(question: str, who: Principal) -> dict | None:
    """The /ask body for a bare greeting or thank-you: no search, no model, the text is not logged."""
    if len(question) > SMALLTALK_MAX_CHARS:
        return None
    kind = smalltalk(question, names=auth.first_names(auth_config().get("db_path")))
    if kind is None:
        return None
    _audit({"endpoint": "ask", "user": who.user_id, "role": who.role, "smalltalk": kind})
    return {
        "found": False,
        "scope": access_scope(who),
        "plan": None,
        "resolution": None,
        "timeline": [],
        "timings_ms": {},
        "sentences": [],
        "sources": [],
        "smalltalk": kind,
        "about": _about(who) if kind in ("identity", "access") else None,
    }


def _cached(question: str, who: Principal) -> dict | None:
    hit = answer_cache.get(who, question)
    if hit is not None:
        cited = sorted({d for s in hit["sentences"] for d in s["sources"]})
        _audit({"endpoint": "ask", "user": who.user_id, "role": who.role, "found": hit["found"]} | {
            "cited": cited, "cached": True
        })
    return hit


def _with_question(body: dict, asked_as: str, question: str) -> dict:
    """Tell the UI which text was searched when a follow-up was read with the previous question."""
    return {**body, "asked_as": asked_as, "followup": asked_as != question}


def _general_on() -> bool:
    return bool((config().get("answer") or {}).get("general_fallback", False))


def _general(question: str, c: Caller, body: dict | None = None) -> dict | None:
    """`body` (or an empty one) answered from general knowledge; None when the model declines."""
    name = c.user.display_name if c.user else c.persona
    title = c.user.title if c.user else ""
    try:
        company = str((config().get("answer") or {}).get("company") or "")
        now = datetime.now().astimezone()
        text = general_answer(summary_generator(), question, now, name, title, company)
    except LLMError as e:
        audit_log.error("general answer failed: %s", type(e).__name__)
        return None
    if text is None:
        return None
    _audit({"endpoint": "ask", "user": c.principal.user_id, "role": c.principal.role, "general": True})
    sentences = [{"text": text, "sources": []}]
    return {**(body or _not_found(c.principal)), "sentences": sentences, "sources": [], "general": True}


def _or_general(out: dict, asked_as: str, c: Caller) -> dict:
    if out["found"] or not _general_on():
        return out
    return _general(asked_as, c, out) or out


@app.post("/ask")
def ask(body: AskIn, c: AsCaller) -> dict:
    who = c.principal
    small = _smalltalk(body.question, who)
    if small is not None:
        return small
    if _general_on() and is_clock_question(body.question):
        clock = _general(body.question, c)
        if clock is not None:
            return _with_question(clock, body.question, body.question)
    asked_as = followup(body.question, body.context)
    hit = _cached(asked_as, who)
    if hit is not None:
        return _with_question(hit, asked_as, body.question)
    pipe = pipeline()
    out = _or_general(_answer_body(pipe, pipe.ask(asked_as, who)), asked_as, c)
    answer_cache.put(who, asked_as, out)
    return _with_question(out, asked_as, body.question)


@app.post("/ask/stream")
def ask_stream(body: AskIn, c: AsCaller) -> StreamingResponse:
    """/ask as server-sent events: `front` (plan, change banner, versions) as soon as the resolver is
    done, then `answer` (the /ask body); `status` {"step": "general"} in between when the mail had nothing and
the model answers from general knowledge. The caller is checked before the stream starts. Small talk,
    a time or date question and a cached answer are a single `answer` event."""
    who = c.principal
    small = _smalltalk(body.question, who)
    clock = _general_on() and small is None and is_clock_question(body.question)
    asked_as = followup(body.question, body.context)
    hit = _cached(asked_as, who) if small is None and not clock else None
    pipe = pipeline() if small is None and hit is None and not clock else None

    def events():
        if small is not None:
            yield f"event: answer\ndata: {json.dumps(small)}\n\n"
            return
        if clock:
            data = _general(body.question, c) or _not_found(who)
            yield f"event: answer\ndata: {json.dumps(_with_question(data, body.question, body.question))}\n\n"
            return
        if hit is not None:
            yield f"event: answer\ndata: {json.dumps(_with_question(hit, asked_as, body.question))}\n\n"
            return
        try:
            for step, answer in pipe.ask_steps(asked_as, who):
                if step == "front":
                    data = _with_question(_front_body(pipe, answer), asked_as, body.question)
                else:
                    data = _answer_body(pipe, answer)
                    if not data["found"] and _general_on():
                        # tell the UI why the wait goes on: the mail had nothing, the model is asked
                        yield f"event: status\ndata: {json.dumps({'step': 'general'})}\n\n"
                    data = _or_general(data, asked_as, c)
                    answer_cache.put(who, asked_as, data)
                    data = _with_question(data, asked_as, body.question)
                yield f"event: {step}\ndata: {json.dumps(data)}\n\n"
        except Exception as e:  # noqa: BLE001 - the stream has started; report the failure as an event
            audit_log.error("ask/stream failed: %s", type(e).__name__)
            yield f"event: error\ndata: {json.dumps({'error': type(e).__name__})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _not_found(who: Principal) -> dict:
    return {
        "found": False,
        "scope": access_scope(who),
        "plan": None,
        "resolution": None,
        "timeline": [],
        "timings_ms": {},
        "sentences": [],
        "sources": [],
        "smalltalk": None,
    }


def _front_body(pipe: Pipeline, answer: Answer) -> dict:
    return {
        "found": answer.found,
        "scope": answer.scope,
        "plan": _plan(answer),
        "resolution": _resolution(pipe, answer),
        "timeline": _timeline(pipe, answer),
        "timings_ms": answer.timings_ms,
    }


def _answer_body(pipe: Pipeline, answer: Answer) -> dict:
    cited = sorted({d for _, ids in answer.sentences for d in ids})
    return {
        **_front_body(pipe, answer),
        "sentences": [{"text": text, "sources": list(ids)} for text, ids in answer.sentences],
        "sources": [_source(pipe, Candidate(d, "", pipe.store.messages[d].date, "")) for d in cited],
        "smalltalk": None,
    }


@app.post("/timeline")
def timeline(body: AskIn, who: AsPrincipal) -> dict:
    pipe = pipeline()
    return _front_body(pipe, pipe.resolve(body.question, who))


_built_generator: list[Generator] = []


def summary_generator() -> Generator:
    """The answerer's model when it has one (M3 is loaded once for /ask and the summaries)."""
    shared = getattr(pipeline().answerer, "generator", None)
    if shared is not None:
        return shared
    if not _built_generator:
        _built_generator.append(make_generator(config()))
    return _built_generator[0]


# The lambdas look the functions up at request time, so tests can replace them.
app.include_router(
    make_router(
        principal=current_principal,
        generator=lambda: summary_generator(),
        config=lambda: config(),
        audit=lambda event: audit_log.info(json.dumps(event)),
    )
)


# ----------------------------------------------------------------------------- inbox and changes


def _mailbox(who: Caller) -> str:
    if not who.mailbox:
        raise HTTPException(status_code=404, detail="no mailbox is linked to this account")
    return who.mailbox


def _inbox_item(m: Message) -> dict:
    return {
        "doc_id": m.doc_id,
        "date": m.date.isoformat(),
        "sender": m.sender,
        "subject": m.subject,
        "excerpt": _excerpt(m.body),
    }


def _iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


@app.get("/inbox")
def inbox(who: AsCaller, day: date | None = None) -> dict:
    """Mail to the account's mailbox on `day` (default: its latest day with readable mail), newest first.
    prev_day / next_day are the nearest days with readable mail."""
    mailbox = _mailbox(who)
    pipe = pipeline()
    found = inbox_day(pipe.store, mailbox, pipe.access_index.readable(who.principal), day)
    shown = [m.doc_id for m in found.messages]
    _audit({"endpoint": "inbox", "user": who.principal.user_id, "role": who.principal.role, "shown": shown})
    return {
        "mailbox": mailbox,
        "day": _iso(found.day),
        "prev_day": _iso(found.prev_day),
        "next_day": _iso(found.next_day),
        "scope": access_scope(who.principal),
        "items": [_inbox_item(m) for m in found.messages],
    }


class DigestIn(BaseModel):
    day: date | None = None


@app.post("/inbox/digest")
def inbox_digest(body: DigestIn, who: AsCaller) -> dict:
    """The /summarize body over one day of the inbox; every summary sentence names the mail it rests on."""
    mailbox = _mailbox(who)
    pipe = pipeline()
    found = inbox_day(pipe.store, mailbox, pipe.access_index.readable(who.principal), body.day)
    text, parts = digest_text(found.messages)
    result: dict = {"summary": [], "decisions": [], "tasks": [], "parts": 0}
    if parts:
        try:
            result = summarize_text(text, summary_generator())
        except (LLMError, ImportError) as e:
            raise HTTPException(status_code=503, detail="the summary model is not available") from e
        for sentence in result["summary"]:
            scores = [(cite.support(sentence["text"], t), -i, d) for i, (d, t) in enumerate(parts)]
            best = max(scores)
            sentence["sources"] = [best[2]] if best[0] >= cite.TAU_CITE else []
    actor = {"user": who.principal.user_id, "role": who.principal.role}
    _audit({"endpoint": "inbox/digest", **actor, "messages": len(parts), "parts": result["parts"]})
    return {
        "title": f"{mailbox} {_iso(found.day) or ''}".strip(),
        "day": _iso(found.day),
        **result,
        "sources": [_source(pipe, Candidate(d, "", pipe.store.messages[d].date, "")) for d, _ in parts],
    }


@app.get("/changes")
def changes(
    who: AsCaller,
    limit: int = Query(default=20, ge=1, le=100),
    before: str | None = Query(default=None, max_length=200),
) -> dict:
    """Change announcements the caller can read, each with its first readable earlier version, newest
    first. `before` takes `next_before` of the previous page, or a date."""
    try:
        cursor = parse_before(before)
    except ValueError as e:
        raise HTTPException(status_code=422, detail="before must be a date or a next_before cursor") from e
    pipe = pipeline()
    page, next_before = visible_changes(
        pipe.store, config(), pipe.access_index.readable(who.principal), limit, cursor
    )
    items = []
    for change, old in page:
        new_msg = pipe.store.messages[change.new]
        items.append(
            {
                "id": f"{change.new}>{old}",
                "group": new_msg.group_id,
                "topic": _SUBJECT_PREFIX.sub("", new_msg.subject or "").strip() or "(no subject)",
                "changed_at": change.changed_at.isoformat(),
                "old": _source(pipe, Candidate(old, "", pipe.store.messages[old].date, "")),
                "new": _source(pipe, Candidate(change.new, "", new_msg.date, "")),
            }
        )
    return {"items": items, "next_before": next_before, "scope": access_scope(who.principal)}

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
