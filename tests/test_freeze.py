"""Freezing the question drafts (#10): the provenance gate and the output files."""

import hashlib
import json

import pytest

from orgmemory.labels import freeze


def row(qid, author="ann", notes="", split="test", qtype="standard"):
    return {
        "qid": qid,
        "split": split,
        "qtype": qtype,
        "author": author,
        "notes": notes,
        "department": "legal",
    }


def test_unverified_drafts_never_freeze():
    for allow in (False, True):
        with pytest.raises(freeze.FreezeError, match="not verified"):
            freeze.merge_drafts(
                [row("A", notes="llm-drafted")], human_written=["ann"], allow_unconfirmed=allow
            )


def test_unmarked_items_need_their_authors_confirmation():
    rows = [row("A"), row("B", notes="llm-drafted; verified by Bob")]
    with pytest.raises(freeze.FreezeError, match="ann: 1"):
        freeze.merge_drafts(rows)
    assert len(freeze.merge_drafts(rows, human_written=["Ann"])["test"]) == 2
    assert len(freeze.merge_drafts(rows, allow_unconfirmed=True)["test"]) == 2


def test_sets_are_split_sorted_and_duplicates_refused():
    rows = [row("T2"), row("T1"), row("D1", split="val"), row("X1", qtype="trap")]
    sets = freeze.merge_drafts(rows, human_written=["ann"])
    assert [r["qid"] for r in sets["test"]] == ["T1", "T2"]
    assert [r["qid"] for r in sets["dev"]] == ["D1"]
    assert [r["qid"] for r in sets["traps"]] == ["X1"]
    with pytest.raises(freeze.FreezeError, match="duplicate"):
        freeze.merge_drafts([row("A"), row("A")], human_written=["ann"])


def test_checksums_match_the_files_and_shortfalls_are_reported(tmp_path):
    sets = freeze.merge_drafts([row("A")], human_written=["ann"])
    sums = freeze.write_sets(sets, tmp_path)
    for name, digest in sums.items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
        assert f"{digest}  {name}" in (tmp_path / "SHA256SUMS").read_text()
    assert json.loads((tmp_path / "test.jsonl").read_text())["qid"] == "A"
    assert freeze.freeze_counts(sets)["test"]["below_target"]["standard"] == 109


def test_a_candidate_set_cannot_be_written_into_questions():
    with pytest.raises(SystemExit):
        freeze.main(["--allow-unconfirmed", "--out-dir", "questions/candidates"])
