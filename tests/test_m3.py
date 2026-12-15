"""M3 answerer, citation alignment, training data and L5 scoring (#18). No model is loaded."""

from datetime import datetime, timedelta, timezone

import pytest

from orgmemory import registry
from orgmemory.schemas import Candidate, Chunk, QueryPlan, Resolution, TimeWindow
from orgmemory.summarize import cite
from orgmemory.summarize.eval_m3 import rouge_l, score
from orgmemory.summarize.m3 import M3Answerer, select_sources
from orgmemory.summarize.prompt import NOT_FOUND, SYSTEM_QA
from orgmemory.summarize.train_lora import IGNORE, encode, encode_all, training_mix

T = datetime(2001, 5, 1, tzinfo=timezone.utc)


def test_parse_reads_citations_after_each_sentence():
    out = "The garage opens in April. [2] Parking moves there. [1][3] Staff were told."
    assert cite.parse(out, 3) == [
        ("The garage opens in April.", (1,)),
        ("Parking moves there.", (0, 2)),
        ("Staff were told.", ()),
    ]
    assert cite.parse("One fact. [7] Two facts. [1] [1]", 2) == [("One fact.", ()), ("Two facts.", (0,))]


@pytest.mark.parametrize("out", ["NOT_FOUND", " NOT_FOUND.", "not_found", "NOT_FOUND NOT_FOUND"])
def test_parse_refusal(out):
    assert cite.parse(out, 4) is None


def test_align_keeps_supported_citations_moves_wrong_ones_and_flags_the_rest():
    sources = ["the garage opens in april near the tower", "parking permits cost forty dollars monthly"]
    sentences = [
        ("The garage opens in April.", (0,)),
        ("Parking permits cost forty dollars.", (0,)),  # cited the wrong source
        ("Bonuses were cancelled entirely.", (1,)),  # no source says this
    ]
    assert cite.align(sentences, sources, tau=0.5) == [
        ("The garage opens in April.", (0,), True),
        ("Parking permits cost forty dollars.", (1,), True),
        ("Bonuses were cancelled entirely.", (), False),
    ]


def _cand(doc: str, i: int = 0, score: float = 1.0) -> Candidate:
    return Candidate(doc_id=doc, chunk_id=f"{doc}:{i}", date=T, group_id="g", scores={"m2": score})


def test_select_sources_puts_resolver_versions_first_without_repeats():
    old, new = _cand("old"), _cand("new")
    ranked = [_cand("x"), new, _cand("y"), _cand("z"), old]
    res = Resolution(as_of=old, current=new, changed=True)
    assert [c.doc_id for c in select_sources(res, ranked, 4)] == ["old", "new", "x", "y"]
    assert [c.doc_id for c in select_sources(Resolution(None, None, False), ranked, 2)] == ["x", "new"]


def test_select_sources_hides_later_versions_from_as_of_questions():
    def at(doc, day):
        return Candidate(doc_id=doc, chunk_id=f"{doc}:0", date=T + timedelta(days=day), group_id="g")

    old, new, later_x = at("old", -5), at("new", 5), at("x", 3)
    ranked = [later_x, new, at("y", -1), old]
    res = Resolution(as_of=old, current=new, changed=True)
    as_of = QueryPlan(text="q", now=T, window=TimeWindow(T, T), intent="as_of", explicit_date=True)
    assert [c.doc_id for c in select_sources(res, ranked, 4, as_of)] == ["old", "y"]
    current = QueryPlan(text="q", now=T, window=TimeWindow(T, T), intent="current", explicit_date=False)
    assert [c.doc_id for c in select_sources(res, ranked, 4, current)] == ["old", "new", "x", "y"]
    nothing_yet = Resolution(as_of=None, current=new, changed=False)
    assert select_sources(nothing_yet, [later_x, new], 4, as_of) == []  # answerer then says not found


class FakeStore:
    def __init__(self, chunks):
        self.chunks = chunks


class FakeGenerator:
    def __init__(self, output: str):
        self.output, self.seen = output, []

    def generate(self, batch, max_new_tokens):
        self.seen += list(batch)
        return [self.output] * len(batch)


def _plan(text: str = "When does the garage open?") -> QueryPlan:
    return QueryPlan(text=text, now=T, window=TimeWindow(T, T), intent="current", explicit_date=False)


def _store():
    return FakeStore(
        [
            Chunk(
                "a:0",
                "a",
                "2001-04-01 | kim@enron.com | Garage\nThe new garage opens in April near the tower.",
            ),
            Chunk(
                "b:0",
                "b",
                "2001-04-02 | bob@enron.com | Parking\nParking permits cost forty dollars a month.",
            ),
        ]
    )


def test_m3_answer_cites_doc_ids_of_the_chunks_it_was_shown():
    gen = FakeGenerator(
        "The garage opens in April. [1] Permits cost forty dollars. [2] Also [9] nothing else."
    )
    ans = M3Answerer(_store(), gen, tau_cite=0.5).answer(
        _plan(), Resolution(as_of=None, current=_cand("a"), changed=False), [_cand("a"), _cand("b")]
    )
    assert ans.found
    assert ans.sentences[:2] == [
        ("The garage opens in April.", ("a",)),
        ("Permits cost forty dollars.", ("b",)),
    ]
    assert all(set(ids) <= {"a", "b"} for _, ids in ans.sentences)
    system, user = gen.seen[0][0], gen.seen[0][1]
    assert system == {"role": "system", "content": SYSTEM_QA}
    assert "[1] 2001-04-01 | kim@enron.com | Garage\nThe new garage" in user["content"]


def test_m3_refusal_and_empty_sources_are_not_found():
    res = Resolution(as_of=None, current=_cand("a"), changed=False)
    assert not M3Answerer(_store(), FakeGenerator(NOT_FOUND)).answer(_plan(), res, [_cand("a")]).found
    unknown = Resolution(as_of=None, current=_cand("zz"), changed=False)
    gen = FakeGenerator("anything [1]")
    assert not M3Answerer(_store(), gen).answer(_plan(), unknown, [_cand("zz")]).found
    assert gen.seen == []  # the model is not called without sources


def test_m3_is_registered():
    registry.load_components()
    assert "m3" in registry.names("answerer")


def test_training_mix_keeps_all_l5_and_caps_l6():
    l5 = [{"id": f"a{i}"} for i in range(10)]
    l6 = [{"id": f"b{i}"} for i in range(50)]
    mix = training_mix(l5, l6, 0.5, seed=1)
    assert len(mix) == 15 and {r["id"] for r in l5} <= {r["id"] for r in mix}
    assert mix == training_mix(l5, l6, 0.5, seed=1) and mix != training_mix(l5, l6, 0.5, seed=2)


class CharTokenizer:
    """One token per character; a Qwen-like chat template."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<s>{m['role']}\n{m['content']}</s>\n" for m in messages)
        return text + ("<s>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def _chat(answer: str):
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": answer},
    ]


def test_encode_puts_loss_on_the_answer_only():
    e = encode(CharTokenizer(), _chat("It opens in April. [1]"), max_len=1000)
    learned = "".join(chr(t) for t, lab in zip(e["input_ids"], e["labels"], strict=True) if lab != IGNORE)
    assert learned == "It opens in April. [1]</s>\n"
    assert e["labels"][0] == IGNORE and len(e["labels"]) == len(e["input_ids"])


def test_encode_drops_long_examples_and_rejects_a_template_that_moves_the_prompt():
    rows = [
        {"source": "qmsum", "messages": _chat("short")},
        {"source": "qmsum", "messages": _chat("x" * 500)},
    ]
    kept, counts = encode_all(CharTokenizer(), rows, max_len=100)
    assert len(kept) == 1 and counts == {"qmsum": 1, "dropped_too_long": 1}

    class Moving(CharTokenizer):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return ("X" if add_generation_prompt else "Y") + super().apply_chat_template(messages)

    with pytest.raises(ValueError, match="chat template"):
        encode(Moving(), _chat("a"), max_len=100)


def test_rouge_l():
    assert rouge_l("the cat sat", "the cat sat") == 1.0
    assert rouge_l("the cat", "a dog") == 0.0
    assert rouge_l("the cat sat on the mat", "the cat on a mat") == pytest.approx(
        2 * (4 / 6) * (4 / 5) / (4 / 6 + 4 / 5)
    )


def test_score_counts_refusals_and_citations():
    src = [{"text": "the garage opens in april"}, {"text": "permits cost forty dollars"}]
    rows = [
        {"target": "The garage opens in April. [1]", "sources": src, "gold_sources": [1]},
        {"target": "Permits cost forty dollars. [2]", "sources": src, "gold_sources": [2]},
        {"target": NOT_FOUND, "sources": src, "gold_sources": []},
        {"target": NOT_FOUND, "sources": src, "gold_sources": []},
    ]
    outputs = ["The garage opens in April. [1]", "NOT_FOUND", "NOT_FOUND", "Permits cost money. [2]"]
    m = score(rows, outputs, tau=0.3)
    assert m["refusal_precision"] == 0.5 and m["refusal_recall"] == 0.5 and m["false_refusals"] == 0.5
    assert m["cited"] == 1.0 and m["citation_precision"] == 1.0 and m["supported"] == 1.0
    assert m["rouge_l"] == 1.0 and m["answered_examples_scored"] == 1


def test_extractive_generator_answers_from_source_one_without_a_model():
    from orgmemory.summarize.m3 import ExtractiveGenerator

    gen = ExtractiveGenerator()
    ans = M3Answerer(_store(), gen).answer(
        _plan(), Resolution(as_of=None, current=_cand("a"), changed=False), [_cand("a"), _cand("b")]
    )
    assert ans.found and ans.sentences == [("The new garage opens in April near the tower.", ("a",))]
    assert gen.generate([[{"role": "user", "content": "Question: x"}]], 10) == [NOT_FOUND]


def test_subsample_is_seeded_keeps_order_and_reaches_the_tail():
    from orgmemory.summarize.train_lora import subsample

    rows = [{"i": i} for i in range(226)]
    a = subsample(rows, 50)
    assert a == subsample(rows, 50)
    assert [r["i"] for r in a] == sorted(r["i"] for r in a)
    assert any(r["i"] >= 192 for r in a)
    assert subsample(rows, None) == rows and subsample(rows, 500) == rows
