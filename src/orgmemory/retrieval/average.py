"""Average a fine-tuned M1 or M2 checkpoint with the model it was trained from (#14, #15).

    python -m orgmemory.retrieval.average m1 checkpoints/m1/raw_seed42 checkpoints/m1/seed42
    python -m orgmemory.retrieval.average m2 checkpoints/m2_time/raw_seed42 checkpoints/m2_time/seed42

Training on the weak labels alone makes both models worse on the dev questions: the L1 queries are pieces
of e-mails, not questions somebody asks. The mean of the weights before and after training (WiSE-FT,
Wortsman et al., 2022) keeps the zero-shot behaviour and part of what was learned. The share of the
trained weights is fixed at 0.5 and is not tuned; the dev numbers are in results/retrieval_dev/README.md.

Runs on the CPU. `average.json` in the output folder records where the weights came from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from orgmemory.utils.config import load_config


def average_state(base: dict[str, Any], tuned: dict[str, Any], share: float = 0.5) -> dict[str, Any]:
    """share * tuned + (1 - share) * base for every float tensor; other buffers come from `tuned`."""
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must be in [0, 1], not {share}")
    if base.keys() != tuned.keys():
        differ = sorted(base.keys() ^ tuned.keys())
        raise ValueError(f"the checkpoint does not come from this base model; keys differ: {differ[:5]}")
    return {k: (1 - share) * base[k] + share * v if v.is_floating_point() else v for k, v in tuned.items()}


def load_model(kind: str, path: str, max_tokens: int) -> tuple[Any, Any]:
    """(model to save, module that holds its weights)."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    if kind == "m1":
        model = SentenceTransformer(path, device="cpu")
        return model, model
    model = CrossEncoder(path, num_labels=1, max_length=max_tokens, device="cpu")
    return model, model.model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=["m1", "m2"])
    ap.add_argument("checkpoint", help="the fine-tuned checkpoint")
    ap.add_argument("out")
    ap.add_argument("--config", default=None, help="override of configs/default.yaml")
    ap.add_argument("--base", default=None, help="default: m1.base or m2.base of the config")
    ap.add_argument("--share", type=float, default=0.5, help="weight of the fine-tuned model")
    args = ap.parse_args(argv)
    if not Path(args.checkpoint).is_dir():
        ap.error(f"no checkpoint at {args.checkpoint}")
    if Path(args.out).resolve() == Path(args.checkpoint).resolve():
        ap.error("the output would overwrite the fine-tuned checkpoint")

    cfg = load_config(args.config)
    base = args.base or cfg[args.kind]["base"]
    max_tokens = cfg["rerank"]["max_tokens"]
    _, base_module = load_model(args.kind, base, max_tokens)
    model, module = load_model(args.kind, args.checkpoint, max_tokens)  # keeps the saved query prompt
    module.load_state_dict(average_state(base_module.state_dict(), module.state_dict(), args.share))
    model.save_pretrained(args.out)
    record = {"base": base, "checkpoint": args.checkpoint, "share": args.share}
    (Path(args.out) / "average.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**record, "out": args.out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
