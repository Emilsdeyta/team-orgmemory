"""B1: dense retrieval with a bi-encoder over chunks (issue #5; M1 replaces the encoder in #14).

The corpus is encoded once; a query is one matrix-vector product against all chunk vectors (an exact
flat inner-product search, the same as a FAISS IndexFlatIP). Vectors are L2-normalised, so the
inner product is the cosine. Unreadable chunks are masked before ranking (docs/ARCHITECTURE.md §4.1).

Encoders, chosen by `retrieval.dense` in the config:
  * a sentence-transformers model name or checkpoint path, e.g. `BAAI/bge-base-en-v1.5` (B1) or the
    M1 checkpoint; needs sentence-transformers and torch (pinned when the M1 run fixes their
    versions, #14);
  * `hashing`: hashed bag of words. No download and no model: for the toy corpus, `make dev` and CI,
    so the contract tests exercise the real retrieval code. Never reported as a result.

Encoded corpora are cached in `retrieval.dense_cache` next to a manifest with the encoder name and a
hash of the chunks: the query encoder must be the encoder that built the index (role B, decision 9).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from orgmemory.retrieval.chunk_index import ChunkIndex
from orgmemory.schemas import Candidate, QueryPlan
from orgmemory.store import Store

HASHING = "hashing"
# bge-*-v1.5 models expect this instruction in front of short retrieval queries (not in front of passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder(Protocol):
    name: str

    def encode_corpus(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


class HashingEncoder:
    """Hashed, L2-normalised word counts. Deterministic and dependency-free; a test stand-in only."""

    name = HASHING

    def __init__(self, n_features: int = 2**14) -> None:
        self._vec = HashingVectorizer(
            n_features=n_features, alternate_sign=False, norm="l2", stop_words="english"
        )

    def encode_corpus(self, texts: list[str]) -> np.ndarray:
        return self._vec.transform(texts).toarray().astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._vec.transform([text]).toarray()[0].astype(np.float32)


class SentenceTransformerEncoder:
    """A sentence-transformers bi-encoder: the zero-shot B1 model or a fine-tuned M1 checkpoint."""

    def __init__(self, name: str, batch_size: int = 64, device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # the ML stack is not part of the CI install
            raise ImportError(
                f"dense encoder {name!r} needs sentence-transformers (pip install sentence-transformers)"
            ) from exc
        self.name = name
        self.batch_size = batch_size
        self.model = SentenceTransformer(name, device=device)
        self.query_prefix = BGE_QUERY_PREFIX if "bge-" in name.lower() else ""

    def encode_corpus(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=True
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([self.query_prefix + text], normalize_embeddings=True)
        return np.asarray(vec[0], dtype=np.float32)


def make_encoder(name: str, batch_size: int = 64) -> Encoder:
    return HashingEncoder() if name == HASHING else SentenceTransformerEncoder(name, batch_size=batch_size)


def corpus_fingerprint(chunk_ids: list[str], texts: list[str]) -> str:
    h = hashlib.sha256()
    for cid, text in zip(chunk_ids, texts, strict=True):
        h.update(cid.encode("utf-8"))
        h.update(b"\x00")
        h.update(text.encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


def encode_with_cache(encoder: Encoder, index: ChunkIndex, cache_dir: str | Path | None) -> np.ndarray:
    """Chunk vectors for `index`, read from `cache_dir` if this encoder already encoded these chunks."""
    if cache_dir is None or encoder.name == HASHING:
        return encoder.encode_corpus(index.texts)
    fingerprint = corpus_fingerprint(index.chunk_ids, index.texts)
    key = hashlib.sha256(f"{encoder.name}\n{fingerprint}".encode()).hexdigest()[:16]
    root = Path(cache_dir)
    vec_path, manifest_path = root / f"{key}.npy", root / f"{key}.json"
    if vec_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("encoder") == encoder.name and manifest.get("corpus_sha256") == fingerprint:
            return np.load(vec_path)
    vecs = encoder.encode_corpus(index.texts)
    root.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vecs)
    manifest = {
        "encoder": encoder.name,
        "corpus_sha256": fingerprint,
        "chunks": len(index),
        "dim": int(vecs.shape[1]) if vecs.ndim == 2 else 0,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return vecs


class DenseRetriever:
    """Exact inner-product search over normalised chunk vectors; message score = best chunk score."""

    name = "dense"

    def __init__(
        self,
        store: Store,
        encoder: Encoder,
        cache_dir: str | Path | None = None,
        index: ChunkIndex | None = None,
    ) -> None:
        self.index = index or ChunkIndex(store)
        self.encoder = encoder
        self.vectors = encode_with_cache(encoder, self.index, cache_dir) if len(self.index) else None

    def chunk_scores(self, text: str) -> np.ndarray:
        if self.vectors is None:
            return np.zeros(0, dtype=np.float32)
        return self.vectors @ self.encoder.encode_query(text)

    def retrieve(self, plan: QueryPlan, readable: frozenset[str], k: int) -> list[Candidate]:
        return self.index.top_messages(self.chunk_scores(plan.text), readable, k, self.name)
