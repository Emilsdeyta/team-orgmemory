import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from orgmemory.ingest.chunk import (
    MAX_HEADER_TOKENS,
    chunk_messages,
    drop_boilerplate,
    forwarded_texts,
    main,
    token_counts,
    whitespace_tokenize,
    windows,
)
from orgmemory.schemas import Message
from orgmemory.store import Store, write_jsonl


def _msg(doc_id: str, body: str, subject: str = "Budget") -> Message:
    return Message(
        doc_id=doc_id,
        tenant="t",
        source="enron",
        date=datetime(2001, 5, 1, tzinfo=timezone.utc),
        sender="a@enron.com",
        recipients=("b@enron.com",),
        subject=subject,
        body=body,
        thread_id=doc_id,
        group_id=doc_id,
        split="train",
        participants=frozenset({"a@enron.com", "b@enron.com"}),
        departments=frozenset(),
        visibility="private",
    )


def _spans(n: int, glued: set[int] = frozenset()) -> list[tuple[int, int]]:
    """n one-character tokens; token i is glued to token i-1 (no space) when i is in `glued`."""
    out, pos = [], 0
    for i in range(n):
        if i and i not in glued:
            pos += 1
        out.append((pos, pos + 1))
        pos += 1
    return out


def test_windows_cover_every_token_with_the_stride_overlap():
    w = windows(_spans(100), budget=40, stride=10)
    assert w == [(0, 40), (30, 70), (60, 100)]
    assert windows([], 40, 10) == [(0, 0)]
    assert windows(_spans(5), 40, 10) == [(0, 5)]


def test_window_ends_on_a_word_boundary_unless_that_halves_it():
    # tokens 38-41 are one word: the first window stops before it
    assert windows(_spans(100, glued={39, 40, 41}), budget=40, stride=10)[0] == (0, 38)
    # a 100-token word with no boundary is cut where the budget ends
    assert windows(_spans(100, glued=set(range(1, 100))), budget=40, stride=10)[0] == (0, 40)


def test_chunks_have_header_stay_in_budget_and_slice_the_original_body():
    body = " ".join(f"w{i}" for i in range(600))
    chunks = chunk_messages(
        [_msg("d1", body), _msg("d2", "")], whitespace_tokenize, max_tokens=100, stride=10
    )
    d1 = [c for c in chunks if c.doc_id == "d1"]
    assert [c.chunk_id for c in d1] == [f"d1:{i}" for i in range(len(d1))]
    assert all(c.text.startswith("2001-05-01 | a@enron.com | Budget\n") for c in d1)
    assert token_counts(d1, whitespace_tokenize).max() <= 100
    assert all(c.text.split("\n", 1)[1] in body for c in d1)
    assert d1[-1].text.endswith("w599")
    # an empty body still gets one chunk: its header
    assert [(c.chunk_id, c.text) for c in chunks if c.doc_id == "d2"] == [
        ("d2:0", "2001-05-01 | a@enron.com | Budget")
    ]


def test_long_subject_is_shortened_so_the_body_keeps_room():
    subject = " ".join(["long"] * 200)
    (first, *_) = chunk_messages(
        [_msg("d", "x " * 50, subject)], whitespace_tokenize, max_tokens=100, stride=10
    )
    head, body = first.text.split("\n", 1)
    assert len(head.split()) == MAX_HEADER_TOKENS and len(body.split()) == 100 - MAX_HEADER_TOKENS


def test_cli_writes_chunks_the_store_reads(tmp_path):
    msgs = tmp_path / "m.jsonl"
    write_jsonl([_msg("d1", "one two three " * 100), _msg("d2", "short")], msgs)
    out, stats = tmp_path / "c.jsonl", tmp_path / "s.json"
    argv = ["--messages", str(msgs), "--out", str(out), "--tokenizer", "whitespace", "--counts", str(stats)]
    argv.append("--no-forwarded")
    assert main(argv) == 0
    first = out.read_bytes()
    assert main(argv) == 0 and out.read_bytes() == first  # rebuild gives the same file
    s = json.loads(stats.read_text())
    assert (
        s["messages"] == 2 and s["chunks_over_max_tokens"] == 0 and s["messages_with_several_own_chunks"] == 1
    )
    store = Store.from_jsonl(msgs, out)
    assert len(store.chunks) == s["chunks"] and {c.doc_id for c in store.chunks} == {"d1", "d2"}


def test_store_refuses_chunks_of_another_corpus(tmp_path):
    msgs, other = tmp_path / "m.jsonl", tmp_path / "o.jsonl"
    write_jsonl([_msg("d1", "a"), _msg("d2", "b")], msgs)
    write_jsonl([_msg("d1", "a")], other)
    out = tmp_path / "c.jsonl"
    main(
        [
            "--messages",
            str(other),
            "--out",
            str(out),
            "--tokenizer",
            "whitespace",
            "--counts",
            str(tmp_path / "s"),
            "--no-forwarded",
        ]
    )
    with pytest.raises(ValueError, match="1 messages without a chunk"):
        Store.from_jsonl(msgs, out)


def test_forwarded_text_becomes_marked_extra_chunks_capped():
    body = " ".join(f"w{i}" for i in range(2000))
    chunks = chunk_messages(
        [_msg("d1", "FYI")], whitespace_tokenize, 100, 10, forwarded={"d1": body}, max_forwarded_chunks=4
    )
    assert [c.chunk_id for c in chunks] == ["d1:0", "d1:f0", "d1:f1", "d1:f2", "d1:f3"]
    assert chunks[1].text.startswith("2001-05-01 | a@enron.com | Budget | forwarded\nw0 ")
    assert token_counts(chunks, whitespace_tokenize).max() <= 100


def test_cli_adds_forwarded_chunks_from_clean_and_threads(tmp_path):
    msgs = tmp_path / "m.jsonl"
    write_jsonl([_msg("d1", "FYI"), _msg("d2", "see below")], msgs)
    article = " ".join(["The Enron Center garage opens on April 2 and parking moves there."] * 8)
    clean, threads = tmp_path / "clean.parquet", tmp_path / "threads.parquet"
    pd.DataFrame({"doc_id": ["d1", "d2"], "body": ["FYI", "see below"], "removed": [article, ""]}).to_parquet(
        clean
    )
    pd.DataFrame({"doc_id": ["d1", "d2"], "parent_id": [None, None]}).to_parquet(threads)
    out = tmp_path / "c.jsonl"
    argv = ["--messages", str(msgs), "--out", str(out), "--tokenizer", "whitespace"]
    argv += ["--counts", str(tmp_path / "s.json"), "--clean", str(clean), "--threads", str(threads)]
    assert main(argv) == 0
    ids = [json.loads(line)["chunk_id"] for line in out.read_text(encoding="utf-8").splitlines()]
    assert "d1:f0" in ids and not any(i.startswith("d2:f") for i in ids)
    assert Store.from_jsonl(msgs, out).messages.keys() == {"d1", "d2"}


def test_forwarded_texts_keep_only_unlinked_text_without_notices():
    article = " ".join(["The Enron Center garage opens on April 2 and parking moves there."] * 8)
    notice = "CONFIDENTIALITY NOTICE: this e-mail is intended only for the named addressee."
    header = "-----Original Message-----\nFrom: Kim Ward\nTo: Bob/HOU/ECT@ECT, Sue/HOU/ECT@ECT"
    removed = f"{header}\n\n{article}\n\n{notice}"
    clean = pd.DataFrame({"doc_id": ["a", "b", "c"], "removed": [removed, removed, "too short"]})
    threads = pd.DataFrame({"doc_id": ["a", "b", "c"], "parent_id": [None, "x", None]})
    out = forwarded_texts(clean, threads, min_words=50)
    assert set(out) == {"a"}  # b's quote is its parent's text; c is too short
    assert "From: Kim Ward" in out["a"] and "garage" in out["a"]
    assert "CONFIDENTIALITY" not in out["a"] and "HOU/ECT" not in out["a"]
    # with bodies, text already held by a corpus message is not indexed twice
    with_body = clean.assign(body=["FYI", "", ""])
    corpus = pd.concat(
        [
            with_body,
            pd.DataFrame({"doc_id": ["o", "p"], "removed": ["", ""], "body": [article, "x y z " * 20]}),
        ]
    )
    assert (
        forwarded_texts(
            corpus, pd.concat([threads, pd.DataFrame({"doc_id": ["o", "p"], "parent_id": [None, None]})]), 50
        )
        == {}
    )


def test_drop_boilerplate_keeps_text_that_only_mentions_an_error():
    text = "The price was posted in error and is now 25.\n\nPrivileged and confidential. Do not forward."
    assert drop_boilerplate(text) == "The price was posted in error and is now 25."


def test_drop_boilerplate_removes_header_noise_but_keeps_from_and_subject():
    text = (
        "-----Original Message-----\n"
        "From: Cooke, Ian [mailto:IMCEANOTES-ian+40x@ENRON.com]\n"
        "Sent:\tWednesday, September 12, 2001 10:42 AM\n"
        "To:\tDorland, Chris\n"
        "cc:  \n"
        "06/27/2000 09:11 PM\n"
        "Subject:\tSpreads Data\n"
        "\n"
        "The spread graphs are in the spread charts worksheet, sent at 10:42 as promised."
    )
    assert drop_boilerplate(text) == (
        "From: Cooke, Ian\nSubject:\tSpreads Data\n\n"
        "The spread graphs are in the spread charts worksheet, sent at 10:42 as promised."
    )
