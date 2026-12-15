"""L6 meeting summaries for M3 from MeetingBank (issue #12, ARCHITECTURE §3.5).

    python -m orgmemory.labels.meetingbank

Each MeetingBank item is one agenda item of a city-council meeting: a transcript segment and its
summary. The example is the summary prompt of `summarize/prompt.py` with the summary as target.
Official train and validation splits only; MeetingBank test stays for evaluation.

Kept: transcripts of at most ``max_prompt_tokens`` Qwen tokens with the prompt (so an example fits
the 2,048-token training window with its target) and summaries of at least ``min_summary_words``
words. Items whose transcript repeats one already kept (same text after whitespace) are dropped, so
the model does not see one segment twice. Each filter is counted.

MeetingBank summaries are the agenda text of the item, written before the meeting, so many hold
facts the transcript never says (contract numbers, dates, a different item when the segment is cut
wrong). Training on those teaches the answerer to add facts, against its prompt. An item is kept only
if the transcript holds at least ``min_support`` of the summary's content words and every number in
the summary.

Writes ``data/labels/l6_{train,validation}.jsonl`` and ``results/meetings/l6_counts.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from orgmemory.labels.grounded_qa import content_words
from orgmemory.summarize.prompt import SYSTEM_SUMMARY, chat, summary_user

QWEN_TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_PROMPT_TOKENS = 1700
MAX_TARGET_TOKENS = 300
MIN_SUMMARY_WORDS = 8
MIN_SUPPORT = 0.7
_NUMBER = re.compile(r"\d[\d,.]*\d|\d")
SPLITS = ("train", "validation")


def load_meetingbank(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def qwen_counter(name: str = QWEN_TOKENIZER) -> Callable[[list[str]], list[int]]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(name)
    tok.no_truncation()
    tok.no_padding()
    return lambda texts: [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]


def chat_text(messages: Iterable[dict[str, str]]) -> str:
    """The Qwen2.5 chat template written out, to count tokens without loading transformers."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def supported(summary: str, transcript: str, min_support: float = MIN_SUPPORT) -> bool:
    """Whether the transcript holds ``min_support`` of the summary's content words and all its numbers."""
    words = content_words(summary)
    if not words or len(words & content_words(transcript)) < min_support * len(words):
        return False
    return set(_NUMBER.findall(summary)) <= set(_NUMBER.findall(transcript))


def build_split(
    items: list[dict[str, Any]],
    split: str,
    count: Callable[[list[str]], list[int]],
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
    max_target_tokens: int = MAX_TARGET_TOKENS,
    min_summary_words: int = MIN_SUMMARY_WORDS,
) -> tuple[list[dict], Counter]:
    if split not in SPLITS:
        raise ValueError(f"L6 uses MeetingBank's train and validation splits only, got {split!r}")
    counts: Counter = Counter(items=len(items))
    rows = []
    for it in items:
        transcript = " ".join(str(it.get("transcript") or "").split())
        summary = " ".join(str(it.get("summary") or "").split())
        rows.append((it, transcript, summary, chat(SYSTEM_SUMMARY, summary_user(transcript))))
    prompt_len = count([chat_text(m) for _, _, _, m in rows])
    target_len = count([s for _, _, s, _ in rows])
    seen: set[str] = set()
    out = []
    for (it, transcript, summary, msgs), n_prompt, n_target in zip(rows, prompt_len, target_len, strict=True):
        if not transcript or len(summary.split()) < min_summary_words:
            counts["dropped_short_summary_or_empty"] += 1
            continue
        if n_prompt > max_prompt_tokens or n_target > max_target_tokens:
            counts["dropped_too_long"] += 1
            continue
        if not supported(summary, transcript):
            counts["dropped_summary_not_in_transcript"] += 1
            continue
        key = hashlib.sha1(transcript.lower().encode("utf-8")).hexdigest()
        if key in seen:
            counts["dropped_repeated_transcript"] += 1
            continue
        seen.add(key)
        out.append(
            {
                "id": f"L6-{split}-{len(out) + 1:05d}",
                "split": split,
                "source": "meetingbank",
                "meeting": str(it.get("uid") or it.get("id")),
                "target": summary,
                "messages": msgs + [{"role": "assistant", "content": summary}],
                "prompt_tokens": n_prompt,
            }
        )
    counts["examples"] = len(out)
    return out, counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--meetingbank-dir", default="data/raw/meetingbank")
    ap.add_argument("--out-dir", default="data/labels")
    ap.add_argument("--counts", default="results/meetings/l6_counts.json")
    ap.add_argument("--tokenizer", default=QWEN_TOKENIZER)
    ap.add_argument("--max-prompt-tokens", type=int, default=MAX_PROMPT_TOKENS)
    args = ap.parse_args(argv)

    count = qwen_counter(args.tokenizer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        items = load_meetingbank(Path(args.meetingbank_dir) / f"{split}.json")
        rows, counts = build_split(items, split, count, args.max_prompt_tokens)
        with open(out_dir / f"l6_{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[split] = dict(counts)
    Path(args.counts).parent.mkdir(parents=True, exist_ok=True)
    Path(args.counts).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
