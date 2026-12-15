"""Train M2: the cross-encoder reranker, with or without time words (issue #15, H2a).

    python -m orgmemory.retrieval.train_m2 --variant m2_time --seed 42
    python -m orgmemory.retrieval.train_m2 --variant m2_text --limit 25 --epochs 20 --tag smoke   # overfit

bge-reranker-base with binary cross-entropy, 1 positive : 7 negatives, at most 256 tokens
(docs/ARCHITECTURE.md §5). Both variants see the same questions, positives and negatives in the same
order for a seed; `m2_time` has the time words in front of the passage and `m2_text` does not. Without
that control "time helps" could not be claimed (role B, decision 5). `pairs_sha256` in meta.json hashes
the text-only pairs, so it must be equal for the two variants of a seed.

Needs `data/interim/hybrid_negatives.jsonl`, mined with the zero-shot hybrid:
    python -m orgmemory.retrieval.negatives --retriever hybrid --guarded data/interim/guarded_doc_ids.txt \\
        --out data/interim/hybrid_negatives.jsonl

Writes `checkpoints/<variant>/<tag>seed<seed>/`, a `_trainer` folder to resume from, and
`runs/<date>_<variant>_<tag>s<seed>/`. The validation numbers are on val *label* groups; Stale@1 and TA@1
come from the ablation on the dev questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from orgmemory.retrieval.train_data import (
    M2_VARIANTS,
    ChunkTexts,
    RankingGroup,
    cited_doc_ids,
    m2_groups,
    m2_rows,
    read_jsonl,
    subsample,
    tag_only_top1,
)
from orgmemory.utils.config import load_config
from orgmemory.utils.runs import file_sha256, write_run
from orgmemory.utils.seed import set_seed


def load_mined(path: str | Path, guarded: set[str]) -> dict[str, list[str]]:
    """question doc_id -> mined negatives. Fails if a guarded message got in."""
    mined = {r["query_doc_id"]: list(r["neg_doc_ids"]) for r in read_jsonl(path)}
    leaked = guarded & ({d for docs in mined.values() for d in docs} | mined.keys())
    if leaked:
        raise ValueError(f"{path}: {len(leaked)} guarded messages among the mined negatives; mine again")
    return mined


def message_dates(path: str | Path, doc_ids: set[str]) -> dict[str, datetime]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["doc_id"] in doc_ids:
                out[row["doc_id"]] = datetime.fromisoformat(row["date"])
    return out


def pairs_sha256(groups: Sequence[RankingGroup]) -> str:
    h = hashlib.sha256()
    for row in m2_rows(groups, "m2_text"):
        h.update(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def group_accuracy(model: Any, groups: Sequence[RankingGroup], variant: str) -> dict[str, float]:
    """Share of questions whose positive outscores every negative, per label set."""
    if not groups:
        return {}
    rows = m2_rows(groups, variant)
    scores = np.asarray(
        model.predict([(r["query"], r["passage"]) for r in rows], batch_size=64, show_progress_bar=False),
        dtype=np.float64,
    ).reshape(-1)
    hits: dict[str, list[float]] = {}
    at = 0
    for g in groups:
        s = scores[at : at + 1 + len(g.negatives)]
        at += len(s)
        hits.setdefault(g.source, []).append(float(s[0] > s[1:].max()) if len(s) > 1 else 1.0)
    return {f"{name}_top1": round(100 * float(np.mean(v)), 2) for name, v in sorted(hits.items())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--variant", choices=M2_VARIANTS, required=True)
    ap.add_argument("--config", default=None, help="override of configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's seed")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=None, help="only N questions (overfit check)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=None, help="override m2.train.epochs")
    ap.add_argument("--batch", type=int, default=None, help="override m2.train.batch")
    ap.add_argument("--lr", type=float, default=None, help="override m2.train.lr")
    ap.add_argument(
        "--base", default=None, help="override m2.base, e.g. cross-encoder/ms-marco-MiniLM-L-12-v2"
    )
    ap.add_argument("--out-root", default="checkpoints")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    m2, tr = cfg["m2"], dict(cfg["m2"]["train"])
    for key in ("epochs", "batch", "lr"):
        if getattr(args, key) is not None:
            tr[key] = getattr(args, key)
    seed = cfg["seed"] if args.seed is None else args.seed
    base = args.base or m2["base"]
    tag = f"{args.tag}_" if args.tag else ""
    out = Path(args.out_root) / args.variant / f"{tag}seed{seed}"
    trainer_dir = out.with_name(out.name + "_trainer")

    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
    from transformers.trainer_utils import get_last_checkpoint

    set_seed(seed)
    labels = {k: tr[k] for k in ("l1", "l3", "l4", "l1_val", "l4_val", "mined")}
    l1, l3, l4, l1_val, l4_val = (read_jsonl(labels[k]) for k in ("l1", "l3", "l4", "l1_val", "l4_val"))
    guarded = set(Path(tr["guarded"]).read_text(encoding="utf-8").split())
    mined = load_mined(tr["mined"], guarded)
    ids = cited_doc_ids([], [], [*l4, *l4_val]) | {r["pos_doc_id"] for r in [*l1, *l1_val]}
    ids |= {d for docs in mined.values() for d in docs}
    chunks = ChunkTexts.load(cfg["corpus"]["chunks"], ids)
    dates = message_dates(cfg["corpus"]["messages"], ids)

    make = {
        "now": datetime.fromisoformat(str(cfg["corpus"]["now"])),
        "current_share": tr["current_share"],
        "negatives": tr["negatives"],
    }
    groups = m2_groups(l1, l3, l4, chunks, dates, mined, seed=seed, **make)
    groups = subsample(groups, args.limit, seed)
    val = m2_groups(l1_val, [], l4_val, chunks, dates, mined, seed=0, **make)
    shortcut = tag_only_top1(groups, val)
    rows = m2_rows(groups, args.variant)
    counts = {"questions": dict(Counter(g.source for g in groups)), "pairs": len(rows)}
    print(json.dumps({"variant": args.variant, "seed": seed, **counts, "tag_only_top1": shortcut}))

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    model = CrossEncoder(base, num_labels=1, max_length=cfg["rerank"]["max_tokens"], device=device)
    before = {"val": group_accuracy(model, val, args.variant)}
    if args.limit:
        before["train"] = group_accuracy(model, groups, args.variant)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    targs = CrossEncoderTrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=tr["epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=tr["batch"],
        learning_rate=tr["lr"],
        weight_decay=tr["weight_decay"],
        warmup_steps=0 if args.limit else tr["warmup_steps"],
        bf16=cuda,
        use_cpu=not cuda,
        logging_steps=tr["logging_steps"],
        save_strategy="steps",
        save_steps=tr["save_steps"],
        save_total_limit=1,
        seed=seed,
        data_seed=seed,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=targs,
        train_dataset=Dataset.from_list(rows),
        loss=BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(float(tr["negatives"]))),
    )
    last = get_last_checkpoint(str(trainer_dir)) if args.resume and trainer_dir.is_dir() else None
    t0 = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=last)
    seconds = time.perf_counter() - t0

    model.save_pretrained(str(out))
    metrics = {
        "steps": int(result.global_step),
        "train_loss": round(float(result.training_loss), 4),
        "tag_only_top1": shortcut,
        "before": before,
        "after": {"val": group_accuracy(model, val, args.variant)},
    }
    if args.limit:
        metrics["after"]["train"] = group_accuracy(model, groups, args.variant)
    run = write_run(
        Path(args.runs_dir) / f"{date.today():%Y-%m-%d}_{args.variant}_{tag}s{seed}",
        config={"model": args.variant, "base": base, "seed": seed, "limit": args.limit, "train": tr},
        metrics=metrics,
        history=[h for h in trainer.state.log_history if "loss" in h],
        meta={
            "checkpoint": str(out),
            **counts,
            "pairs_sha256": pairs_sha256(groups),
            "wall_seconds": round(seconds, 1),
            "resumed_from": last,
            "label_sha256": {k: file_sha256(p) for k, p in labels.items()},
        },
    )
    print(json.dumps({"run": str(run), "checkpoint": str(out), **metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
