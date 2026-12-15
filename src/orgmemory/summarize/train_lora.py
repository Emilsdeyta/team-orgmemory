"""Train M3: LoRA on Qwen2.5-1.5B-Instruct with L5 (+ part of L6), issue #18.

    python -m orgmemory.summarize.train_lora --seed 42 --out runs/m3_seed42
    python -m orgmemory.summarize.train_lora --limit 200 --max-steps 30 --out runs/m3_smoke  # overfit
    python -m orgmemory.summarize.train_lora --merge-from runs/m3_seed42/adapter --out runs/m3_seed42

Settings come from ``m3.train`` in the config (ARCHITECTURE §6): LoRA r 16, alpha 32 on all linear
projections, bf16 on GPU, sequences up to 2,048 tokens, loss on the answer tokens only. Each epoch
uses all of L5 and at most ``l6_per_l5`` × |L5| L6 examples (a fixed sample per seed), so the
summaries do not outweigh the grounded format. Evaluation loss on L5 val picks the best checkpoint;
checkpoints let a job that hits the 8-hour limit resume (``--resume``).

Writes ``<out>/adapter`` (LoRA weights + tokenizer), ``<out>/train_metrics.json`` (losses, examples,
tokens per second, peak GPU memory, library versions). ``--merge-from`` trains nothing: it merges an
adapter into the base model and writes ``<out>/merged`` for the GGUF export (#22).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from orgmemory.utils.config import load_config
from orgmemory.utils.seed import set_seed

IGNORE = -100


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def subsample(rows: Sequence[dict], n: int | None, seed: int = 0) -> list[dict]:
    """A seeded sample of ``n`` rows in file order (all rows if ``n`` is None or too large).

    The label files put NOT_FOUND examples last, so a head slice would hold none of them.
    """
    if n is None or n >= len(rows):
        return list(rows)
    keep = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in keep]


def training_mix(l5: Sequence[dict], l6: Sequence[dict], l6_per_l5: float, seed: int) -> list[dict]:
    """All of L5 plus a seeded sample of at most ``l6_per_l5`` × |L5| L6 examples, shuffled."""
    rng = random.Random(seed)
    k = min(len(l6), int(l6_per_l5 * len(l5)))
    mix = list(l5) + rng.sample(list(l6), k)
    rng.shuffle(mix)
    return mix


def encode(tokenizer: Any, messages: Sequence[dict[str, str]], max_len: int) -> dict[str, list[int]] | None:
    """Token ids of the whole chat and labels that are IGNORE outside the assistant turn.

    None if the example is longer than ``max_len`` (dropped and counted, never cut: a cut answer
    would teach the model to stop mid-sentence).
    """
    prompt = tokenizer.apply_chat_template(list(messages[:-1]), tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(list(messages), tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("the chat template does not end the prompt where the answer starts")
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [IGNORE] * len(p_ids) + a_ids}


def encode_all(tokenizer: Any, rows: Sequence[dict], max_len: int) -> tuple[list[dict], Counter]:
    out, counts = [], Counter()
    for r in rows:
        e = encode(tokenizer, r["messages"], max_len)
        if e is None:
            counts["dropped_too_long"] += 1
            continue
        out.append(e)
        counts[r.get("source", "?")] += 1
    return out, counts


class Collator:
    """Right-pads a batch: input ids with the pad token, labels with IGNORE."""

    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, batch: Sequence[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [IGNORE] * (n - len(b["labels"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask),
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None, help="override of configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None, help="default: the config's seed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N training examples (overfit smoke test)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument(
        "--resume", action="store_true", help="continue from the last checkpoint in --out, if any"
    )
    ap.add_argument("--merge-from", default=None, help="adapter to merge into the base; no training")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    m3, tr = cfg["m3"], cfg["m3"]["train"]
    seed = cfg["seed"] if args.seed is None else args.seed
    set_seed(seed)

    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.is_available()
    if args.merge_from:
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(m3["base"], dtype=torch.bfloat16)
        merged = PeftModel.from_pretrained(base, args.merge_from).merge_and_unload()
        merged.save_pretrained(out / "merged")
        AutoTokenizer.from_pretrained(args.merge_from).save_pretrained(out / "merged")
        print(f"merged {args.merge_from} into {m3['base']} -> {out / 'merged'}")
        return 0
    tokenizer = AutoTokenizer.from_pretrained(m3["base"])
    rows = training_mix(read_jsonl(tr["l5"]), read_jsonl(tr["l6"]), tr["l6_per_l5"], seed)
    if args.limit:
        rows = rows[: args.limit]
    train, train_counts = encode_all(tokenizer, rows, tr["max_len"])
    val_rows = read_jsonl(tr["eval"])
    if args.limit:
        val_rows = subsample(val_rows, max(16, args.limit // 10))
    val, val_counts = encode_all(tokenizer, val_rows, tr["max_len"])

    model = AutoModelForCausalLM.from_pretrained(
        m3["base"], dtype=torch.bfloat16 if cuda else torch.float32, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = tr["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )

    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=tr["batch"],
        per_device_eval_batch_size=tr["batch"],
        gradient_accumulation_steps=tr["grad_accum"],
        learning_rate=tr["lr"],
        num_train_epochs=tr["epochs"],
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=tr["warmup_steps"],
        bf16=cuda,
        logging_steps=tr["logging_steps"],
        eval_strategy="steps",
        eval_steps=tr["eval_steps"],
        save_strategy="steps",
        save_steps=tr["eval_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
        dataloader_num_workers=2 if cuda else 0,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        eval_dataset=val,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    last = get_last_checkpoint(targs.output_dir) if args.resume and Path(targs.output_dir).is_dir() else None
    result = trainer.train(resume_from_checkpoint=last)
    seconds = time.perf_counter() - t0
    final_eval = trainer.evaluate()

    model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")

    steps = result.global_step
    seen = steps * tr["batch"] * tr["grad_accum"]
    avg_tokens = sum(len(e["input_ids"]) for e in train) / max(1, len(train))
    metrics = {
        "seed": seed,
        "base": m3["base"],
        "train_examples": dict(train_counts),
        "val_examples": dict(val_counts),
        "steps": steps,
        "train_loss": result.training_loss,
        "eval_loss": final_eval.get("eval_loss"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "resumed_from": last,
        "seconds": round(seconds, 1),
        "tokens_per_second": round(seen * avg_tokens / seconds, 1) if seconds else None,
        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "log": trainer.state.log_history,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "settings": tr,
    }
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("log", "settings")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
