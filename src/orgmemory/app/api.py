"""HTTP API behind the PWA. Owner: Product (role D).

    ORGMEMORY_CONFIG=configs/dev.yaml uvicorn orgmemory.app.api:app

The caller is identified by the `X-Persona` header: inline `personas` in the config (dev/tests) or the
personas in `access.org` (configs/org.yaml). A real deployment replaces this with single sign-on;
everything after the Principal stays the same.

    GET  /health    the process is up
    GET  /ready     the corpus, indexes and models the config names are loaded (503 until then)
    GET  /personas  persona switcher entries (#35)
    POST /ask       answer with citations, the plan and the version timeline (#7)
    POST /timeline  sources and versions only, no answerer: fast first paint (#34)
    POST /summarize summary, decisions and tasks of an uploaded text (#25, app/summarize.py)
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orgmemory import __version__
from orgmemory.access import PersonaSpec, load_org_policy
from orgmemory.app.summarize import make_router
from orgmemory.pipeline import Pipeline, build_pipeline
from orgmemory.schemas import Answer, Candidate, Principal
from orgmemory.utils.config import for_seed, load_config

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="OrgMemory", version=__version__)
audit_log = logging.getLogger("orgmemory.audit")


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@lru_cache(maxsize=1)
def config() -> dict:
    """The config with "{seed}" paths filled with its own `seed`: the API serves one trained seed."""
    cfg = load_config(os.environ.get("ORGMEMORY_CONFIG", "configs/dev.yaml"))
    return for_seed(cfg, int(cfg.get("seed", 42)))


@lru_cache(maxsize=1)
def pipeline() -> Pipeline:
    return build_pipeline(config(), audit=lambda event: audit_log.info(json.dumps(event)))


@lru_cache(maxsize=1)
def persona_specs() -> dict[str, PersonaSpec]:
    """Inline config personas win (dev and tests); otherwise the org policy's demo personas."""
    cfg = config()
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


def principal(persona: str | None) -> Principal:
    spec = persona_specs().get(persona or "")
    if spec is None:
        raise HTTPException(status_code=401, detail="unknown persona")
    return spec.to_principal()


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


@app.post("/ask")
def ask(body: AskIn, x_persona: str | None = Header(default=None)) -> dict:
    who = principal(x_persona)
    pipe = pipeline()
    return _answer_body(pipe, pipe.ask(body.question, who))


@app.post("/ask/stream")
def ask_stream(body: AskIn, x_persona: str | None = Header(default=None)) -> StreamingResponse:
    """/ask as server-sent events: `front` (plan, change banner, versions) as soon as the resolver is
    done, then `answer` (the /ask body). The persona is checked before the stream starts."""
    who = principal(x_persona)
    pipe = pipeline()

    def events():
        try:
            for step, answer in pipe.ask_steps(body.question, who):
                data = _front_body(pipe, answer) if step == "front" else _answer_body(pipe, answer)
                yield f"event: {step}\ndata: {json.dumps(data)}\n\n"
        except Exception as e:  # noqa: BLE001 - the stream has started; report the failure as an event
            audit_log.error("ask/stream failed: %s", type(e).__name__)
            yield f"event: error\ndata: {json.dumps({'error': type(e).__name__})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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
    }


@app.post("/timeline")
def timeline(body: AskIn, x_persona: str | None = Header(default=None)) -> dict:
    who = principal(x_persona)
    pipe = pipeline()
    return _front_body(pipe, pipe.resolve(body.question, who))


# The lambdas look the functions up at request time, so tests can replace them.
app.include_router(
    make_router(
        principal=lambda persona: principal(persona),
        pipeline=lambda: pipeline(),
        config=lambda: config(),
        audit=lambda event: audit_log.info(json.dumps(event)),
    )
)

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
