"""Train M1: fine-tune bge-base-en-v1.5 on L1 + L2 + L3 (issue #14, H1).

    python -m orgmemory.retrieval.train_m1 --seed 42
    python -m orgmemory.retrieval.train_m1 --limit 200 --max-steps 60 --batch 32 --tag smoke   # overfit check

Contrastive training with `CachedMultipleNegativesRankingLoss` (docs/ARCHITECTURE.md §5): the batch is
encoded in mini-batches, so 512 in-batch negatives fit in 20 GB. The three label sets are sampled in
proportion to their size and a batch never holds the same text twice. Hard negatives are BM25 hits of
*other* groups: stage 1 has to find every version of a decision, so versions are never negatives.

Settings come from `m1.train` in the config. Writes
  * `checkpoints/m1/<tag>seed<seed>/`        the model, with the query instruction it was trained with;
  * `checkpoints/m1/<tag>seed<seed>_trainer/` checkpoints a resubmitted job resumes from (`--resume`);
  * `runs/<date>_m1_<tag>s<seed>/`           config, metrics, loss history, versions (committed).

The metrics here are on L1 val *label* pairs, to watch training. The numbers for the paper are Recall@5
on the dev questions over the whole corpus: `python -m orgmemory.retrieval.eval_dev`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from orgmemory.eval.metrics import load_near_dup_map
from orgmemory.retrieval.dense import BGE_QUERY_PREFIX
from orgmemory.retrieval.train_data import ChunkTexts, cited_doc_ids, m1_datasets, read_jsonl, subsample
from orgmemory.utils.config import load_config
from orgmemory.utils.runs import file_sha256, write_run
from orgmemory.utils.seed import set_seed


def truncate_queries(rows: Sequence[dict[str, str]], tokenizer: Any, max_tokens: int) -> list[dict[str, str]]:
    """Queries cut to `max_tokens` tokens at a token boundary of the original text."""
    out = []
    for r in rows:
        enc = tokenizer(
            r["query"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_tokens,
        )
        offsets = enc["offset_mapping"]
        out.append({**r, "query": r["query"][: offsets[-1][1]] if offsets else r["query"]})
    return out


def pair_recall(
    model: Any, rows: Sequence[dict[str, str]], ks: Sequence[int] = (1, 5, 10)
) -> dict[str, float]:
    """Recall@k of each query's positive among all positives and hard negatives of `rows`."""
    if not rows:
        return {}
    negatives = [r["negative"] for r in rows if "negative" in r]
    passages = list(dict.fromkeys([r["positive"] for r in rows] + negatives))
    position = {p: i for i, p in enumerate(passages)}
    q = np.asarray(model.encode([r["query"] for r in rows], normalize_embeddings=True, batch_size=64))
    p = np.asarray(model.encode(passages, normalize_embeddings=True, batch_size=64))
    scores = q @ p.T
    gold = np.array([position[r["positive"]] for r in rows])
    ranks = (scores > scores[np.arange(len(rows)), gold][:, None]).sum(axis=1)
    return {f"recall_at_{k}": round(float((ranks < k).mean() * 100), 2) for k in ks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None, help="override of configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's seed")
    ap.add_argument("--tag", default="", help="name of a variant, e.g. smoke or b128e4")
    ap.add_argument("--limit", type=int, default=None, help="only N training pairs per label set")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=None, help="override m1.train.batch")
    ap.add_argument("--epochs", type=float, default=None, help="override m1.train.epochs")
    ap.add_argument("--lr", type=float, default=None, help="override m1.train.lr")
    ap.add_argument("--base", default=None, help="override m1.base (a tiny model for tests)")
    ap.add_argument("--out-root", default="checkpoints/m1")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--resume", action="store_true", help="continue from the last trainer checkpoint, if any")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    m1, tr = cfg["m1"], dict(cfg["m1"]["train"])
    for key in ("batch", "epochs", "lr"):
        if getattr(args, key) is not None:
            tr[key] = getattr(args, key)
    seed = cfg["seed"] if args.seed is None else args.seed
    base = args.base or m1["base"]
    tag = f"{args.tag}_" if args.tag else ""
    out = Path(args.out_root) / f"{tag}seed{seed}"
    trainer_dir = Path(args.out_root) / f"{tag}seed{seed}_trainer"

    import torch
    from datasets import Dataset, DatasetDict
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
    from sentence_transformers.training_args import BatchSamplers, MultiDatasetBatchSamplers
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(seed)
    labels = {k: tr[k] for k in ("l1", "l2", "l3", "l1_val")}
    l1, l2, l3, l1_val = (read_jsonl(labels[k]) for k in ("l1", "l2", "l3", "l1_val"))
    chunks = ChunkTexts.load(cfg["corpus"]["chunks"], cited_doc_ids([*l1, *l1_val], l2))
    clusters = load_near_dup_map(tr["clusters"])
    rows = m1_datasets(
        l1, l2, l3, chunks, clusters=clusters, hard_negatives_top=tr["hard_negatives_top"], seed=seed
    )
    val = m1_datasets(
        l1_val, [], [], chunks, clusters=clusters, hard_negatives_top=tr["hard_negatives_top"], seed=0
    )["l1"]
    rows = {name: subsample(r, args.limit, seed) for name, r in rows.items() if r}

    cuda = torch.cuda.is_available()
    model = SentenceTransformer(base, device="cuda" if cuda else "cpu")
    model.max_seq_length = tr["max_len"] + 2  # chunks are counted without [CLS] and [SEP]
    rows = {name: truncate_queries(r, model.tokenizer, tr["max_query_len"]) for name, r in rows.items()}
    val = truncate_queries(val, model.tokenizer, tr["max_query_len"])

    def prefixed(items: Sequence[dict[str, str]]) -> list[dict[str, str]]:
        return [{**r, "query": BGE_QUERY_PREFIX + r["query"]} for r in items]

    rows, val = {name: prefixed(r) for name, r in rows.items()}, prefixed(val)
    model.prompts = {"query": BGE_QUERY_PREFIX, "document": ""}  # saved with the model; serving reads it
    counts = {name: len(r) for name, r in rows.items()}
    print(json.dumps({"pairs": counts, "val_pairs": len(val), "train": tr, "seed": seed}))

    before = {"l1_val": pair_recall(model, val)}
    if args.limit:
        before["train_l1"] = pair_recall(model, rows["l1"])

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=tr["epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=tr["batch"],
        learning_rate=tr["lr"],
        weight_decay=tr["weight_decay"],
        warmup_steps=tr["warmup_steps"],
        bf16=cuda,
        use_cpu=not cuda,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        multi_dataset_batch_sampler=MultiDatasetBatchSamplers.PROPORTIONAL,
        logging_steps=tr["logging_steps"],
        save_strategy="steps",
        save_steps=tr["save_steps"],
        save_total_limit=1,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=targs,
        train_dataset=DatasetDict({name: Dataset.from_list(r) for name, r in rows.items()}),
        loss=CachedMultipleNegativesRankingLoss(model, scale=tr["scale"], mini_batch_size=tr["mini_batch"]),
    )
    last = get_last_checkpoint(str(trainer_dir)) if args.resume and trainer_dir.is_dir() else None
    t0 = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=last)
    seconds = time.perf_counter() - t0

    model.save_pretrained(str(out))
    metrics = {
        "steps": int(result.global_step),
        "train_loss": round(float(result.training_loss), 4),
        "before": before,
        "after": {"l1_val": pair_recall(model, val)},
    }
    if args.limit:
        metrics["after"]["train_l1"] = pair_recall(model, rows["l1"])
    run = write_run(
        Path(args.runs_dir) / f"{date.today():%Y-%m-%d}_m1_{tag}s{seed}",
        config={"model": "m1", "base": base, "seed": seed, "limit": args.limit, "train": tr},
        metrics=metrics,
        history=[h for h in trainer.state.log_history if "loss" in h],
        meta={
            "checkpoint": str(out),
            "pairs": counts,
            "wall_seconds": round(seconds, 1),
            "resumed_from": last,
            "label_sha256": {k: file_sha256(p) for k, p in labels.items()},
        },
    )
    print(json.dumps({"run": str(run), "checkpoint": str(out), **metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
