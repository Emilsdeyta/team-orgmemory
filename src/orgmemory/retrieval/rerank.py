"""M2 rerankers `m2_text` and `m2_time` (issue #15, H2a).

A cross-encoder scores (question, passage) for at most `rerank.max_candidates` messages, each with its best
chunk. The two variants are trained on the same data and differ only in the passage: `m2_time` puts the
message date in front of it as words, relative to the question's window (docs/ARCHITECTURE.md §5):

    [ref: 25 Jun 2002] [doc: 15 Jun 2000, before ref, >1 year] 2000-06-15 | sender | subject ...

The text is built by `train_data.passage_text`, the same function the training set uses.

Versions added by the graph have no retrieval score and come last in the list, so `rerank.graph_slots`
of the places are kept for them; otherwise 50 retrieved messages would always crowd them out.
Candidates that do not fit keep their order below every scored one, with a negative score (M2 scores are
probabilities), so no threshold on the M2 score can let them through.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from orgmemory.labels.temporal import format_time_tag
from orgmemory.retrieval import onnx_runtime
from orgmemory.retrieval.components import tokens
from orgmemory.retrieval.train_data import M2_VARIANTS, passage_text
from orgmemory.schemas import Candidate, QueryPlan
from orgmemory.store import Store

OVERLAP = "overlap"


class PairScorer(Protocol):
    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Relevance in [0, 1] of each passage to the query."""
        ...


class OverlapScorer:
    """Share of the question's words in the passage. No model: toy corpus and CI only, never a result."""

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        words = tokens(query)
        if not words:
            return np.zeros(len(passages))
        return np.array([len(words & tokens(p)) / len(words) for p in passages])


class CrossEncoderScorer:
    """A sentence-transformers cross-encoder; its sigmoid output is the probability of relevance."""

    def __init__(
        self, path: str, max_tokens: int = 256, batch_size: int = 32, device: str | None = None
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        on_gpu = torch.cuda.is_available() if device is None else str(device).startswith("cuda")
        kwargs = {"torch_dtype": torch.bfloat16} if on_gpu else {}
        self.model = CrossEncoder(path, max_length=max_tokens, device=device, model_kwargs=kwargs)
        self.batch_size = batch_size
        self._activation = torch.nn.Sigmoid()

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        out = self.model.predict(
            [(query, p) for p in passages],
            batch_size=self.batch_size,
            activation_fn=self._activation,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float64).reshape(-1)


class OnnxPairScorer:
    """An int8 ONNX cross-encoder exported from an M2 checkpoint (#22)."""

    def __init__(
        self,
        path: str | Path,
        max_tokens: int = 256,
        batch_size: int = 32,
        *,
        session: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.path = Path(path)
        self.metadata = onnx_runtime.read_metadata(self.path)
        self.max_tokens = int(self.metadata.get("max_tokens", max_tokens))
        self.batch_size = batch_size
        self.output_activation = str(self.metadata.get("output_activation", "")).lower()
        self.session = session if session is not None else onnx_runtime.load_session(self.path)
        self._inputs = onnx_runtime.input_names(self.session)
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else onnx_runtime.load_tokenizer(self.path, max_length=self.max_tokens)
        )

    def _predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=np.float64)
        scores = []
        for i in range(0, len(pairs), self.batch_size):
            ids, masks = onnx_runtime.encode_batch(self.tokenizer, pairs[i : i + self.batch_size])
            array = onnx_runtime.run(self.session, self._inputs, ids, masks).reshape(-1)
            scores.extend(array.tolist())
        result = np.asarray(scores, dtype=np.float64)
        if self.output_activation in {"logit", "logits"} or (
            not self.output_activation
            and result.size
            and (result.min() < 0.0 or result.max() > 1.0)
        ):
            result = 1.0 / (1.0 + np.exp(-result))
        return result

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        return self._predict([(query, passage) for passage in passages])


def make_scorer(path: str, max_tokens: int, batch_size: int) -> PairScorer:
    if path == OVERLAP:
        return OverlapScorer()
    if str(path).lower().endswith(".onnx"):
        return OnnxPairScorer(path, max_tokens, batch_size)
    return CrossEncoderScorer(path, max_tokens, batch_size)


def select_for_scoring(
    candidates: list[Candidate], max_candidates: int, graph_slots: int
) -> tuple[list[Candidate], list[Candidate]]:
    """(scored, rest), both in input order. Places the graph does not use go to retrieved messages."""
    added = [i for i, c in enumerate(candidates) if c.via.startswith("graph")]
    found = [i for i, c in enumerate(candidates) if not c.via.startswith("graph")]
    n_added = min(len(added), max(graph_slots, max_candidates - len(found)), max_candidates)
    chosen = set(added[:n_added]) | set(found[: max_candidates - n_added])
    return (
        [c for i, c in enumerate(candidates) if i in chosen],
        [c for i, c in enumerate(candidates) if i not in chosen],
    )


class M2Reranker:
    def __init__(
        self,
        store: Store,
        scorer: PairScorer,
        variant: str,
        max_candidates: int = 30,
        graph_slots: int = 10,
    ) -> None:
        if variant not in M2_VARIANTS:
            raise ValueError(f"unknown M2 variant {variant!r}; expected one of {M2_VARIANTS}")
        self.variant = variant
        self.scorer = scorer
        self.max_candidates = max_candidates
        self.graph_slots = graph_slots
        self._text = {c.chunk_id: c.text for c in store.chunks}

    def passage(self, plan: QueryPlan, cand: Candidate) -> str:
        tag = format_time_tag(plan.window.start, plan.window.end, cand.date)
        return passage_text(self._text[cand.chunk_id], tag, self.variant)

    def rerank(self, plan: QueryPlan, candidates: list[Candidate]) -> list[Candidate]:
        if not candidates:
            return []
        scored, rest = select_for_scoring(candidates, self.max_candidates, self.graph_slots)
        values = self.scorer.score(plan.text, [self.passage(plan, c) for c in scored])
        for cand, value in zip(scored, values, strict=True):
            cand.scores.pop("m2", None)
            cand.scores["m2"] = float(value)  # last key: Candidate.score reads the last stage's score
        for i, cand in enumerate(rest, start=1):
            cand.scores.pop("m2", None)
            cand.scores["m2"] = -float(i)
        return sorted(scored, key=lambda c: -c.score) + rest


def make_m2(store: Store, cfg: dict, variant: str) -> M2Reranker:
    r = cfg["rerank"]
    model = r.get("model") or r[variant]
    scorer = make_scorer(model, r.get("max_tokens", 256), r.get("batch_size", 32))
    return M2Reranker(store, scorer, variant, r.get("max_candidates", 30), r.get("graph_slots", 10))
