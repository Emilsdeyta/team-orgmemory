"""L5 (QMSum grounded QA) and L6 (MeetingBank summaries) for M3, issue #12."""

import json
import re

import pytest

from orgmemory.ingest.chunk import whitespace_tokenize
from orgmemory.labels import grounded_qa as gq
from orgmemory.labels import meetingbank as mb
from orgmemory.summarize.prompt import NOT_FOUND, SYSTEM_QA, qa_user

ROLES = {
    "product": ["Project Manager", "Marketing", "User Interface", "Industrial Designer"],
    "academic": ["Professor B", "PhD A", "Grad C"],
    "committee": ["The Chair", "Ms. Smith", "Mr. Jones"],
}


def _tag(*nums: int) -> str:
    """Numbers as letters: content words are letter-only."""
    return "z".join("".join("abcdefghij"[int(c)] for c in str(n)) for n in nums)


def _meeting(dom: str, seed: int, n_turns: int = 150, n_queries: int = 6) -> dict:
    """A transcript where turn 10*q+5 holds the unique facts of query q."""
    speakers = ROLES[dom]
    turns = []
    for i in range(n_turns):
        words = " ".join(f"filler{dom}{_tag(seed, i, j)}" for j in range(12))
        turns.append({"speaker": speakers[i % len(speakers)], "content": f"{{vocalsound}} {words} ."})
    queries = []
    for q in range(n_queries):
        k = 10 * q + 5
        facts = [f"fact{dom}{_tag(seed, q, j)}" for j in range(6)]
        turns[k]["content"] = "We decided " + " ".join(facts) + " {disfmarker} ."
        queries.append(
            {
                "query": f"What about topic{dom}{_tag(seed, q)}?",
                "answer": f"They decided {' '.join(facts[:3])}. Then {' '.join(facts[3:])}.",
                "relevant_text_span": [[str(k - 1), str(k + 1)]],
            }
        )
    return {
        "topic_list": [{"topic": "Opening", "relevant_text_span": [["0", str(n_turns - 1)]]}],
        "specific_query_list": queries,
        "meeting_transcripts": turns,
    }


def test_clean_turn_drops_marks_and_respaces():
    assert gq.clean_turn("Um {disfmarker} we 're done , I think . @ @ It 's {vocalsound} fine") == (
        "Um we're done, I think. It's fine"
    )


def test_domain_from_speaker_labels():
    assert gq.domain(_meeting("product", 0)) == "product"
    assert gq.domain(_meeting("academic", 0)) == "academic"
    assert gq.domain(_meeting("committee", 0)) == "committee"


def test_meeting_sources_fit_budget_and_map_turns():
    m = _meeting("product", 0)
    m["meeting_transcripts"][3]["content"] = "{vocalsound}"  # empty after cleanup: no line
    sources = gq.meeting_sources("train000", m, whitespace_tokenize, max_tokens=40, stride=4)
    assert sources
    for s in sources:
        assert len(whitespace_tokenize([f"{s.header}\n{s.text}"])[0]) <= 40
        assert "{" not in s.text
        assert not s.text.rstrip().endswith(":")  # no dangling speaker label
        assert s.header.startswith("meeting train000 | ")
    assert not any(line.endswith(": ") or line.endswith(":") for s in sources for line in s.text.split("\n"))
    holder = [s for s in sources if f"factproduct{_tag(0, 0, 0)}" in s.text]
    assert holder and all(5 in s.turns for s in holder)


def test_build_split_targets_cite_gold_and_not_found_comes_from_other_domains():
    meetings = [_meeting(d, i) for i, d in enumerate(["product", "academic", "committee"] * 3)]
    rows, counts = gq.build_split(meetings, "train", lambda t: whitespace_tokenize(t), seed=1)
    answered = [r for r in rows if r["target"] != NOT_FOUND]
    nf = [r for r in rows if r["target"] == NOT_FOUND]
    assert counts["answered"] == len(answered) == 54
    assert len(nf) == round(54 * 0.15 / 0.85)
    for r in rows:
        assert len(r["sources"]) == gq.N_SOURCES
        assert r["messages"][0]["content"] == SYSTEM_QA
        assert r["messages"][-1]["content"] == r["target"]
        assert r["messages"][1]["content"] == qa_user(
            r["question"], [(s["header"], s["text"]) for s in r["sources"]]
        )
    for r in answered:
        cited = {int(n) for n in re.findall(r"\[(\d)\]", r["target"])}
        assert cited and cited <= set(r["gold_sources"])
        facts = re.findall(r"fact\w+", r["target"])
        gold_text = " ".join(r["sources"][i - 1]["text"] for i in r["gold_sources"])
        assert all(f in gold_text for f in facts)
    for r in nf:
        assert r["gold_sources"] == []
        own = r["meeting"].split("-")[0]
        assert all(own not in s["header"] for s in r["sources"])
        assert not any(re.search(r"fact\w+", s["text"]) and s["text"] in r["question"] for s in r["sources"])
    assert {r["sources"][r["gold_sources"][0] - 1]["header"] for r in answered}  # gold not always [1]
    assert len({r["gold_sources"][0] for r in answered}) > 1


def test_build_split_refuses_test():
    with pytest.raises(ValueError, match="train and val"):
        gq.build_split([], "test", whitespace_tokenize)


def test_evidence_that_does_not_fit_is_dropped_not_cut():
    m = _meeting("product", 0, n_queries=1)
    q = m["specific_query_list"][0]
    q["answer"] = (
        "They decided " + " ".join(f"word{_tag(i)}" for i in range(20)) + "."
    )  # only "decided" in the span
    rows, counts = gq.build_split([m, _meeting("academic", 1)], "val", whitespace_tokenize)
    assert counts["dropped_evidence_does_not_fit"] == 1
    assert all(r["question"] != q["query"] or r["target"] == NOT_FOUND for r in rows)


def _mb_item(uid: str, transcript: str, summary: str) -> dict:
    return {"uid": uid, "id": uid, "transcript": transcript, "summary": summary}


def test_meetingbank_keeps_only_supported_short_summaries():
    def count(texts):
        return [len(t.split()) for t in texts]

    body = "The council approved the parking permit plan for district 4 after a short debate on fees today ."
    items = [
        _mb_item(
            "a_1", body, "Council approved the parking permit plan for district 4 after debate on fees."
        ),
        _mb_item(
            "a_2", body, "Council approved the parking permit plan for district 7 after debate on fees."
        ),
        _mb_item(
            "a_3",
            body + " extra",
            "A contract with Acme LLP adding consulting services for the airport hall.",
        ),
        _mb_item(
            "a_4", " " + body, "Council approved the parking permit plan for district 4 after debate on fees."
        ),
        _mb_item("a_5", body, "Approved."),
        _mb_item(
            "a_6", body * 40, "Council approved the parking permit plan for district 4 after debate on fees."
        ),
    ]
    rows, counts = mb.build_split(items, "train", count, max_prompt_tokens=400)
    assert [r["meeting"] for r in rows] == ["a_1"]
    assert counts["dropped_summary_not_in_transcript"] == 2  # number 7 missing; words missing
    assert counts["dropped_repeated_transcript"] == 1
    assert counts["dropped_short_summary_or_empty"] == 1
    assert counts["dropped_too_long"] == 1
    assert rows[0]["messages"][-1] == {"role": "assistant", "content": rows[0]["target"]}
    with pytest.raises(ValueError, match="train and validation"):
        mb.build_split(items, "test", count)


def test_meetingbank_loader_reads_json_lines(tmp_path):
    p = tmp_path / "train.json"
    p.write_text(
        "\n".join(json.dumps(_mb_item(f"u_{i}", "t", "s")) for i in range(3)) + "\n", encoding="utf-8"
    )
    assert [x["uid"] for x in mb.load_meetingbank(p)] == ["u_0", "u_1", "u_2"]
