"""HTTP API. Planned endpoints: /ask, /timeline, /commitments, /digest, /summarize, /ingest."""

from fastapi import FastAPI

from orgmemory import __version__

app = FastAPI(title="OrgMemory", version=__version__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}
