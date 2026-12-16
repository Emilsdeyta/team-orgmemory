"""Score an answerer model on L5 (QMSum grounded QA), issue #18.

    python -m orgmemory.summarize.eval_m3 --adapter runs/m3_seed42/adapter --out runs/m3_seed42/l5_val
    python -m orgmemory.summarize.eval_m3 --out runs/zs_1p5b/l5_val                     # 1.5B zero-shot
    python -m orgmemory.summarize.eval_m3 --server http://127.0.0.1:8080 --out runs/m3_q4/l5_val  # GGUF
    python -m orgmemory.summarize.eval_m3 --base Qwen/Qwen2.5-7B-Instruct --load-in-4bit \\
        --out runs/zs_7b/l5_val

Same prompt for every model, greedy decoding, at most ``answer.max_new_tokens`` new tokens.
Development numbers only (L5 val); the reported generation results come from the frozen test sets.

Metrics:
  * refusal precision / recall: ``NOT_FOUND`` predicted on the examples whose sources lack the answer;
  * false refusals: answerable examples the model refused;
  * cited: share of answer sentences that carry a citation as written;
  * citation precision: cited sources that are gold sources (answerable examples);
  * supported: share of answer sentences that `cite.align` keeps with a source (tau_cite);
  * ROUGE-L F1 against the gold answer, citations removed (lower-cased word tokens, no stemming).
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

from orgmemory.summarize import cite
from orgmemory.summarize.train_lora import read_jsonl, subsample
from orgmemory.utils.config import load_config

_TOKEN = re.compile(r"[a-z0-9]+")
_MARK = re.compile(r"\s*\[\d+\]")


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 over lower-cased alphanumeric tokens."""
    a, b = _TOKEN.findall(prediction.lower()), _TOKEN.findall(reference.lower())
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def score(rows: Sequence[dict], outputs: Sequence[str], tau: float = cite.TAU_CITE) -> dict:
    nf_gold = [r["target"] == cite.NOT_FOUND for r in rows]
    nf_pred = [cite.is_not_found(o) for o in outputs]
    tp = sum(g and p for g, p in zip(nf_gold, nf_pred, strict=True))
    n_sent = n_cited_sent = n_supported = n_cites = n_gold_cites = 0
    rouge = []
    for r, o, g, p in zip(rows, outputs, nf_gold, nf_pred, strict=True):
        if g or p:
            continue
        parsed = cite.parse(o, len(r["sources"])) or []
        aligned = cite.align(parsed, [s["text"] for s in r["sources"]], tau)
        n_sent += len(parsed)
        n_cited_sent += sum(bool(ids) for _, ids in parsed)
        n_supported += sum(ok for _, _, ok in aligned)
        gold = set(r["gold_sources"])
        for _, ids in parsed:
            n_cites += len(ids)
            n_gold_cites += sum(i + 1 in gold for i in ids)
        rouge.append(rouge_l(_MARK.sub("", o), _MARK.sub("", r["target"])))

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    answerable = len(rows) - sum(nf_gold)
    return {
        "examples": len(rows),
        "not_found_examples": sum(nf_gold),
        "refusal_precision": ratio(tp, sum(nf_pred)),
        "refusal_recall": ratio(tp, sum(nf_gold)),
        "false_refusals": ratio(sum(p and not g for g, p in zip(nf_gold, nf_pred, strict=True)), answerable),
        "cited": ratio(n_cited_sent, n_sent),
        "citation_precision": ratio(n_gold_cites, n_cites),
        "supported": ratio(n_supported, n_sent),
        "rouge_l": round(sum(rouge) / len(rouge), 4) if rouge else None,
        "answered_examples_scored": len(rouge),
        "empty_outputs": sum(not o.strip() for o in outputs),
        "tau_cite": tau,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="default: m3.train.eval (L5 val)")
    ap.add_argument("--base", default=None, help="default: m3.base")
    ap.add_argument("--adapter", default=None, help="LoRA adapter; none = zero-shot")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--server", default=None, help="llama-server URL: score the GGUF it serves instead (#22)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True, help="writes <out>/predictions.jsonl and <out>/metrics.json")
    args = ap.parse_args(argv)

    from orgmemory.summarize.m3 import HFGenerator

    cfg = load_config(args.config)
    m3 = cfg["m3"]
    rows = subsample(read_jsonl(args.data or m3["train"]["eval"]), args.limit)
    if args.server:
        from orgmemory.llm import LlamaServerClient

        gen = LlamaServerClient(args.server, timeout=300.0)
    else:
        gen = HFGenerator(args.base or m3["base"], args.adapter, load_in_4bit=args.load_in_4bit)
    max_new = cfg["answer"]["max_new_tokens"]
    outputs: list[str] = []
    for i in range(0, len(rows), args.batch):
        outputs += gen.generate([r["messages"][:-1] for r in rows[i : i + args.batch]], max_new)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r, o in zip(rows, outputs, strict=True):
            f.write(
                json.dumps({"id": r["id"], "output": o, "target": r["target"]}, ensure_ascii=False) + "\n"
            )
    metrics = score(rows, outputs, m3.get("tau_cite", cite.TAU_CITE)) | {
        "base": args.base or m3["base"],
        "adapter": args.adapter,
        "load_in_4bit": args.load_in_4bit,
        "server": args.server,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
