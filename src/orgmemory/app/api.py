"""HTTP API behind the PWA. Owner: Product (role D).

    ORGMEMORY_CONFIG=configs/dev.yaml uvicorn orgmemory.app.api:app

The caller is identified by the `X-Persona` header (demo personas from the config). A real deployment
replaces this with single sign-on; everything after the Principal stays the same.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from orgmemory import __version__
from orgmemory.pipeline import Pipeline, build_pipeline
from orgmemory.schemas import Candidate, Principal
from orgmemory.utils.config import load_config

app = FastAPI(title="OrgMemory", version=__version__)
audit_log = logging.getLogger("orgmemory.audit")


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@lru_cache(maxsize=1)
def config() -> dict:
    return load_config(os.environ.get("ORGMEMORY_CONFIG", "configs/dev.yaml"))


@lru_cache(maxsize=1)
def pipeline() -> Pipeline:
    return build_pipeline(config(), audit=lambda event: audit_log.info(json.dumps(event)))


def principal(persona: str | None) -> Principal:
    p = config().get("personas", {}).get(persona or "")
    if p is None:
        raise HTTPException(status_code=401, detail="unknown persona")
    return Principal(user_id=p["user_id"], role=p["role"], departments=frozenset(p.get("departments", ())))


def _source(pipe: Pipeline, c: Candidate | None) -> dict | None:
    if c is None:
        return None
    m = pipe.store.messages[c.doc_id]
    return {"doc_id": m.doc_id, "date": m.date.date().isoformat(), "sender": m.sender, "subject": m.subject}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/personas")
def personas() -> list[dict]:
    return [{"id": k, "role": v["role"]} for k, v in config().get("personas", {}).items()]


@app.post("/ask")
def ask(body: AskIn, x_persona: str | None = Header(default=None)) -> dict:
    who = principal(x_persona)
    pipe = pipeline()
    answer = pipe.ask(body.question, who)
    cited = sorted({d for _, ids in answer.sentences for d in ids})
    res = answer.resolution
    return {
        "found": answer.found,
        "scope": answer.scope,
        "sentences": [{"text": text, "sources": list(ids)} for text, ids in answer.sentences],
        "sources": [_source(pipe, Candidate(d, "", pipe.store.messages[d].date, "")) for d in cited],
        "resolution": None
        if res is None
        else {
            "as_of": _source(pipe, res.as_of),
            "current": _source(pipe, res.current),
            "changed": res.changed,
        },
        "timings_ms": answer.timings_ms,
    }
