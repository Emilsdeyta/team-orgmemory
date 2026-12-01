"""Name → implementation, per pipeline stage.

Each module registers its implementations in its own `components.py`:

    @register("retriever", "bm25s")
    def make_bm25s(store, cfg):
        return Bm25Retriever(store, **cfg.get("retrieval", {}))

and the config picks one by name (`pipeline.retriever: bm25s`). Nobody edits another module's file,
so four people can add implementations in parallel without merge conflicts.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

STAGES = ("planner", "retriever", "expander", "reranker", "resolver", "answerer")
COMPONENT_MODULES = (
    "orgmemory.query.components",
    "orgmemory.retrieval.components",
    "orgmemory.graph.components",
    "orgmemory.summarize.components",
)

Factory = Callable[..., Any]
_REGISTRY: dict[str, dict[str, Factory]] = {stage: {} for stage in STAGES}


def register(stage: str, name: str) -> Callable[[Factory], Factory]:
    if stage not in _REGISTRY:
        raise ValueError(f"unknown stage {stage!r}; stages are {STAGES}")

    def deco(factory: Factory) -> Factory:
        if name in _REGISTRY[stage]:
            raise ValueError(f"{stage} {name!r} is registered twice")
        _REGISTRY[stage][name] = factory
        return factory

    return deco


def load_components() -> None:
    for module in COMPONENT_MODULES:
        importlib.import_module(module)


def names(stage: str) -> list[str]:
    load_components()
    return sorted(_REGISTRY[stage])


def create(stage: str, name: str, store: Any, cfg: dict) -> Any:
    load_components()
    try:
        factory = _REGISTRY[stage][name]
    except KeyError:
        raise KeyError(f"no {stage} named {name!r}; registered: {sorted(_REGISTRY[stage])}") from None
    return factory(store, cfg)
