from pathlib import Path

import pytest

from orgmemory.pipeline import build_pipeline
from orgmemory.schemas import Principal
from orgmemory.store import Store
from orgmemory.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "tests" / "fixtures" / "toy_org.jsonl"


@pytest.fixture(scope="session")
def dev_cfg() -> dict:
    cfg = load_config(ROOT / "configs" / "dev.yaml", default=ROOT / "configs" / "default.yaml")
    cfg["corpus"]["messages"] = str(TOY)
    return cfg


@pytest.fixture(scope="session")
def toy_store() -> Store:
    return Store.from_jsonl(TOY)


@pytest.fixture(scope="session")
def personas(dev_cfg) -> dict[str, Principal]:
    return {
        name: Principal(p["user_id"], p["role"], frozenset(p.get("departments", ())))
        for name, p in dev_cfg["personas"].items()
    }


@pytest.fixture()
def pipe(dev_cfg, toy_store):
    return build_pipeline(dev_cfg, store=toy_store)
