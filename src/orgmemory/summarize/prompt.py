"""The M3 prompts, shared by the training labels (L5, L6; #12) and the answerer (#18).

One template for both, so the model is trained on exactly the prompt the product sends
(ARCHITECTURE §5, "Why M3 needs L5"): a question, at most four numbered sources each with a
``header`` line, an answer that cites ``[n]`` after every sentence, or exactly ``NOT_FOUND``.
"""

from __future__ import annotations

from collections.abc import Sequence

NOT_FOUND = "NOT_FOUND"

SYSTEM_QA = (
    "Answer the question using only the numbered sources. After each sentence, cite the source it "
    f"comes from as [n]. If the sources do not answer the question, reply exactly {NOT_FOUND}."
)
SYSTEM_SUMMARY = "Summarize the text in a few sentences. Use only facts stated in the text."


def qa_user(question: str, sources: Sequence[tuple[str, str]]) -> str:
    """The user turn: the question, then sources as ``[n] header`` + text."""
    parts = [f"Question: {question}", "", "Sources:"]
    for i, (header, text) in enumerate(sources, 1):
        parts += [f"[{i}] {header}", text, ""]
    return "\n".join(parts).rstrip()


def summary_user(text: str) -> str:
    return f"Text:\n{text}"


def chat(system: str, user: str, assistant: str | None = None) -> list[dict[str, str]]:
    """Messages in the chat format the tokenizer's template expects; the assistant turn for training."""
    out = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if assistant is not None:
        out.append({"role": "assistant", "content": assistant})
    return out
