"""M3 answerer (#18): Qwen2.5-1.5B-Instruct with the L5/L6 LoRA adapter.

The prompt is the one L5 trains on (`summarize/prompt.py`): the question and at most
``max_chunks`` numbered chunks, the resolver's versions first (as of the question's date, then the
current one) and then the best-ranked others. The output is checked by `cite.align`, so every cited
doc_id comes from a chunk the model was shown, and the chunks are already limited to what the
asker may read.

Generation sits behind `Generator`, so the deployed llama.cpp model (#22) and test fakes plug in the
same way as `HFGenerator`, which is used for training-time evaluation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from orgmemory.schemas import Answer, Candidate, Chunk, QueryPlan, Resolution
from orgmemory.store import Store
from orgmemory.summarize import cite
from orgmemory.summarize.prompt import NOT_FOUND, SYSTEM_QA, chat, qa_user

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class Generator(Protocol):
    def generate(self, batch: Sequence[list[dict[str, str]]], max_new_tokens: int) -> list[str]:
        """Greedy completions of chat prompts, one per prompt."""
        ...


class ExtractiveGenerator:
    """No model: the first sentence of source [1], cited. For the toy corpus and CI (`m3.generator`)."""

    _FIRST_SOURCE = re.compile(r"^\[1\] [^\n]*\n([^\n]*)", re.M)
    _SENTENCE = re.compile(r"(?<=[.!?])\s+")

    def generate(self, batch: Sequence[list[dict[str, str]]], max_new_tokens: int) -> list[str]:
        out = []
        for messages in batch:
            m = self._FIRST_SOURCE.search(messages[-1]["content"])
            text = self._SENTENCE.split(m.group(1).strip(), maxsplit=1)[0] if m else ""
            out.append(f"{text} [1]" if text else NOT_FOUND)
        return out


class HFGenerator:
    """transformers + optional PEFT adapter; bf16 on GPU, optional 4-bit for the 7B reference."""

    def __init__(
        self,
        base: str = BASE_MODEL,
        adapter: str | None = None,
        load_in_4bit: bool = False,
        device: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("M3 needs torch and transformers (pip install -r requirements-gpu.txt)") from e
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs: dict = {"attn_implementation": "sdpa"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["dtype"] = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        if not load_in_4bit:
            model = model.to(self.device)
        self.model = model.eval()

    def generate(self, batch: Sequence[list[dict[str, str]]], max_new_tokens: int) -> list[str]:
        texts = [
            self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch
        ]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.model.device
        )
        with self.torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new = out[:, enc["input_ids"].shape[1] :]
        return [t.strip() for t in self.tokenizer.batch_decode(new, skip_special_tokens=True)]


def split_chunk(chunk: Chunk) -> tuple[str, str]:
    """(header, text) of a chunk stored as header + newline + window."""
    header, _, text = chunk.text.partition("\n")
    return header, text


def select_sources(
    resolution: Resolution, ranked: Sequence[Candidate], max_chunks: int, plan: QueryPlan | None = None
) -> list[Candidate]:
    """The resolver's as-of and current versions first, then the best-ranked others; one per chunk.

    For an as-of question nothing dated after the window is shown: the model would otherwise answer
    from a later version (dev: 5 of 12 "not yet decided" items). The later change still reaches the
    user through ``resolution.changed`` and the timeline, not through the answer text.
    """
    cutoff = plan.window.end if plan is not None and plan.intent == "as_of" else None
    picked: dict[str, Candidate] = {}
    for c in [resolution.as_of, resolution.current, *ranked]:
        if c is None or c.chunk_id in picked or len(picked) >= max_chunks:
            continue
        if cutoff is not None and c.date > cutoff:
            continue
        picked[c.chunk_id] = c
    return list(picked.values())


class M3Answerer:
    def __init__(
        self,
        store: Store,
        generator: Generator,
        max_chunks: int = 4,
        max_new_tokens: int = 150,
        tau_cite: float = cite.TAU_CITE,
    ) -> None:
        self.chunks = {c.chunk_id: c for c in store.chunks}
        self.generator = generator
        self.max_chunks = max_chunks
        self.max_new_tokens = max_new_tokens
        self.tau_cite = tau_cite

    def answer(self, plan: QueryPlan, resolution: Resolution, ranked: list[Candidate]) -> Answer:
        sources = [
            c for c in select_sources(resolution, ranked, self.max_chunks, plan) if c.chunk_id in self.chunks
        ]
        if not sources:
            return Answer(found=False, sentences=[], resolution=resolution)
        pairs = [split_chunk(self.chunks[c.chunk_id]) for c in sources]
        output = self.generator.generate([chat(SYSTEM_QA, qa_user(plan.text, pairs))], self.max_new_tokens)[0]
        parsed = cite.parse(output, len(sources))
        if parsed is None or not parsed:
            return Answer(found=False, sentences=[], resolution=resolution)
        aligned = cite.align(parsed, [text for _, text in pairs], self.tau_cite)
        sentences = [(s, tuple(dict.fromkeys(sources[i].doc_id for i in ids))) for s, ids, _ in aligned]
        return Answer(found=True, sentences=sentences, resolution=resolution)


def make_generator(cfg: dict) -> Generator:
    """The text generator the config names; the answerer and `/summarize` (#25) share this choice."""
    m3, ans = cfg.get("m3", {}), cfg.get("answer", {})
    generator_name = str(m3.get("generator", "hf"))
    answer_model = ans.get("model")
    if generator_name == "extractive":
        return ExtractiveGenerator()
    if generator_name in {"llama", "llama.cpp", "llamacpp"} or str(answer_model or "").lower().endswith(
        ".gguf"
    ):
        from orgmemory.llm import LlamaServerClient

        llm = cfg.get("llm", {}) or {}
        return LlamaServerClient(
            base_url=m3.get("llm_url") or ans.get("llm_url") or llm.get("url"),
            timeout=float(m3.get("llm_timeout", ans.get("llm_timeout", llm.get("timeout", 120.0)))),
            model=str(m3.get("llm_model") or ans.get("llm_model") or llm.get("model") or "m3"),
        )
    return HFGenerator(m3.get("base", BASE_MODEL), m3.get("adapter"))


def make_m3(store: Store, cfg: dict) -> M3Answerer:
    m3, ans = cfg.get("m3", {}), cfg.get("answer", {})
    return M3Answerer(
        store,
        make_generator(cfg),
        ans.get("max_chunks", 4),
        ans.get("max_new_tokens", 150),
        m3.get("tau_cite", cite.TAU_CITE),
    )
