"""B1: dense retrieval with a bi-encoder over chunks (issue #5; M1 replaces the encoder in #14).

The corpus is encoded once into a FAISS flat inner-product index (`IndexFlatIP`, exact search; the
`faiss.index` artifact of docs/ARCHITECTURE.md §3). Vectors are L2-normalised, so the inner product is
the cosine. The asker's readable set is passed to FAISS as an `IDSelectorBitmap`, so unreadable
chunks are excluded inside the search itself, before anything is ranked (§4.1).

Encoders, chosen by `retrieval.dense` in the config:
  * a sentence-transformers model name or checkpoint path, e.g. `BAAI/bge-base-en-v1.5` (B1) or the
    M1 checkpoint; needs sentence-transformers and torch (pinned when the M1 run fixes their
    versions, #14);
  * an exported `.onnx` model path, e.g. `artifacts/current/models/m1.onnx` (int8, #22); needs
    onnxruntime and tokenizers, and reads its tokenizer/metadata sidecars written by `export_onnx`;
  * `hashing`: hashed bag of words. No download and no model: for the toy corpus, `make dev` and CI,
    so the contract tests exercise the real retrieval code. Never reported as a result.

Encoded indexes are cached in `retrieval.dense_cache` next to a manifest with the encoder name and a
hash of the chunks: the query encoder must be the encoder that built the index (role B, decision 9).
One exception: an int8 export reads the index of the checkpoint it was exported from, if that index is in
the cache. It is the same model, and int8 on a CPU would need many hours to encode the Enron corpus.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import faiss
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from orgmemory.retrieval import onnx_runtime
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


def checkpoint_fingerprint(name: str) -> str | None:
    """sha256 of a local checkpoint's weight files (or `.onnx` file); None for a Hub model name."""
    root = Path(name)
    if root.is_file():
        files = [root]
        base = root.parent
    elif root.is_dir():
        files = sorted(p for p in root.rglob("*") if p.suffix in {".safetensors", ".bin", ".onnx"})
        base = root
    else:
        files = []
        base = root
    if not files:
        return None
    h = hashlib.sha256()
    for path in files:
        h.update(str(path.relative_to(base)).encode())
        with open(path, "rb") as f:
            for block in iter(lambda f=f: f.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


class SentenceTransformerEncoder:
    """A sentence-transformers bi-encoder: the zero-shot B1 model or a fine-tuned M1 checkpoint.

    On a GPU it runs in bf16 (docs/ARCHITECTURE.md §10: fp32 is several times slower on the slice). M1
    checkpoints store the query instruction they were trained with; a Hub bge model gets the default.
    """

    def __init__(self, name: str, batch_size: int = 64, device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # the ML stack is not part of the CI install
            raise ImportError(
                f"dense encoder {name!r} needs sentence-transformers (pip install sentence-transformers)"
            ) from exc
        import torch

        self.name = name
        self.weights_sha256 = checkpoint_fingerprint(name)
        self.batch_size = batch_size
        on_gpu = torch.cuda.is_available() if device is None else str(device).startswith("cuda")
        kwargs = {"torch_dtype": torch.bfloat16} if on_gpu else {}
        self.model = SentenceTransformer(name, device=device, model_kwargs=kwargs)
        stored = (getattr(self.model, "prompts", None) or {}).get("query")
        self.query_prefix = stored or (BGE_QUERY_PREFIX if "bge-" in name.lower() else "")

    def encode_corpus(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=True
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([self.query_prefix + text], normalize_embeddings=True)
        return np.asarray(vec[0], dtype=np.float32)


class OnnxEncoder:
    """An int8 ONNX dense encoder exported from an M1 (or zero-shot) checkpoint (#22)."""

    def __init__(
        self,
        path: str | Path,
        batch_size: int = 64,
        *,
        session: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.path = Path(path)
        self.name = str(path)
        self.weights_sha256 = checkpoint_fingerprint(self.name)
        self.batch_size = batch_size
        meta = onnx_runtime.read_metadata(self.path)
        self.metadata = meta
        self.source_sha256 = meta.get("source_sha256")  # weights of the checkpoint it was exported from
        self.max_length = int(meta.get("max_length", 512))
        prefix = meta.get("query_prefix")
        if prefix is None:
            prefix = BGE_QUERY_PREFIX if "bge-" in self.name.lower() else ""
        self.query_prefix = str(prefix)
        self.session = session if session is not None else onnx_runtime.load_session(self.path)
        self._inputs = onnx_runtime.input_names(self.session)
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else onnx_runtime.load_tokenizer(self.path, max_length=self.max_length)
        )

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        ids, masks = onnx_runtime.encode_batch(self.tokenizer, texts)
        array = onnx_runtime.run(self.session, self._inputs, ids, masks)
        if array.ndim == 3:
            mask = masks[:, : array.shape[1]].astype(np.float32)[:, :, None]
            array = (array * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        elif array.ndim == 1:
            array = array[None, :]
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        return (array / np.maximum(norms, 1e-12)).astype(np.float32)

    def encode_corpus(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        batches = [
            self._encode(texts[i : i + self.batch_size])
            for i in range(0, len(texts), self.batch_size)
        ]
        return np.vstack(batches).astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]


def make_encoder(name: str, batch_size: int = 64) -> Encoder:
    if name == HASHING:
        return HashingEncoder()
    if str(name).lower().endswith(".onnx"):
        return OnnxEncoder(name, batch_size=batch_size)
    return SentenceTransformerEncoder(name, batch_size=batch_size)


def corpus_fingerprint(chunk_ids: list[str], texts: list[str]) -> str:
    h = hashlib.sha256()
    for cid, text in zip(chunk_ids, texts, strict=True):
        h.update(cid.encode("utf-8"))
        h.update(b"\x00")
        h.update(text.encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


def build_faiss_index(vectors: np.ndarray) -> faiss.Index:
    """Exact inner-product index; FAISS ids are chunk positions in the ChunkIndex."""
    vecs = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def find_index(root: Path, encoder_sha256: str, corpus_sha256: str, chunks: int) -> faiss.Index | None:
    """A cached index of this corpus, built by the encoder with these weights."""
    for manifest_path in sorted(root.glob("*.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index_path = manifest_path.with_suffix(".faiss")
        wanted = (encoder_sha256, corpus_sha256)
        if (manifest.get("encoder_sha256"), manifest.get("corpus_sha256")) == wanted and index_path.exists():
            index = faiss.read_index(str(index_path))
            if index.ntotal == chunks:
                return index
    return None


def load_or_build_index(encoder: Encoder, chunks: ChunkIndex, cache_dir: str | Path | None) -> faiss.Index:
    """The FAISS index of `chunks`, read from `cache_dir` if this encoder already encoded these chunks.

    Cache layout: `<key>.faiss` (the index) and `<key>.json` (manifest: encoder name and weights hash,
    corpus hash, size, dimension). The key covers the encoder and the corpus, so changing either
    re-encodes, also when a checkpoint is trained again under the same path.
    """
    if cache_dir is None or encoder.name == HASHING:
        return build_faiss_index(encoder.encode_corpus(chunks.texts))
    fingerprint = corpus_fingerprint(chunks.chunk_ids, chunks.texts)
    weights = getattr(encoder, "weights_sha256", None)
    key = hashlib.sha256(f"{encoder.name}\n{weights or ''}\n{fingerprint}".encode()).hexdigest()[:16]
    root = Path(cache_dir)
    index_path, manifest_path = root / f"{key}.faiss", root / f"{key}.json"
    if index_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("encoder") == encoder.name and manifest.get("corpus_sha256") == fingerprint:
            index = faiss.read_index(str(index_path))
            if index.ntotal == len(chunks):
                return index
    source = getattr(encoder, "source_sha256", None)
    if source and (index := find_index(root, source, fingerprint, len(chunks))) is not None:
        return index
    index = build_faiss_index(encoder.encode_corpus(chunks.texts))
    root.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    manifest = {
        "encoder": encoder.name,
        "encoder_sha256": weights,
        "corpus_sha256": fingerprint,
        "chunks": len(chunks),
        "dim": int(index.d),
        "index": "IndexFlatIP",
        "faiss": faiss.__version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return index


def readable_selector(mask: np.ndarray) -> faiss.IDSelectorBitmap:
    """FAISS selector that admits exactly the chunk positions where `mask` is True."""
    return faiss.IDSelectorBitmap(np.packbits(mask, bitorder="little"))


class DenseRetriever:
    """Exact FAISS inner-product search restricted to readable chunks; message score = best chunk."""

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
        self.faiss = load_or_build_index(encoder, self.index, cache_dir) if len(self.index) else None

    def search_chunks(self, text: str, readable: frozenset[str], k: int) -> np.ndarray:
        """`search_masked` over the chunks the asker may read."""
        return self.search_masked(text, self.index.readable_mask(readable), k)

    def search_masked(self, text: str, mask: np.ndarray, k: int) -> np.ndarray:
        """Chunk scores, -inf except for the allowed chunks FAISS returned for the k best messages.

        FAISS only ever visits chunks the selector admits. A message can own several chunks, so the
        search depth doubles until it covers k distinct messages or every allowed chunk.
        """
        scores = np.full(len(self.index), -np.inf)
        n_readable = int(mask.sum())
        if self.faiss is None or n_readable == 0 or k <= 0:
            return scores
        query = np.ascontiguousarray(self.encoder.encode_query(text), dtype=np.float32)[None, :]
        params = faiss.SearchParameters(sel=readable_selector(mask))
        depth = min(n_readable, 4 * k)
        while True:
            dist, ids = self.faiss.search(query, depth, params=params)
            found = ids[0] >= 0
            labels, values = ids[0][found], dist[0][found]
            if depth >= n_readable or len(np.unique(self.index.chunk_doc[labels])) >= k:
                break
            depth = min(n_readable, depth * 2)
        scores[labels] = values
        return scores

    def retrieve(self, plan: QueryPlan, readable: frozenset[str], k: int) -> list[Candidate]:
        return self.index.top_messages(self.search_chunks(plan.text, readable, k), readable, k, self.name)
