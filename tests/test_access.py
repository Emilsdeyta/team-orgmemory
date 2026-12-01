"""Access rules on the toy organisation (tests/fixtures/README.md has the expected table)."""

import pytest

from orgmemory.access import AccessIndex, AccessViolation, can_read, check
from orgmemory.store import message_from_dict

EXPECTED = {
    "ceo": {"toy-01", "toy-02", "toy-03", "toy-04", "toy-05", "toy-06", "toy-07"},
    "finance": {"toy-01", "toy-02", "toy-05", "toy-06"},
    "legal": {"toy-03", "toy-05"},
    "analyst": {"toy-01", "toy-02", "toy-05", "toy-06"},
    "trader": {"toy-04", "toy-05"},
}


@pytest.mark.parametrize("persona", sorted(EXPECTED))
def test_readable_sets(persona, personas, toy_store):
    index = AccessIndex(toy_store.messages.values())
    assert index.readable(personas[persona]) == EXPECTED[persona]
    # the index and the plain rule agree
    by_rule = {d for d, m in toy_store.messages.items() if can_read(personas[persona], m)}
    assert by_rule == EXPECTED[persona]


def test_missing_metadata_is_default_deny(personas, toy_store):
    orphan = toy_store.messages["toy-07"]  # no participants, no department, no visibility in the file
    assert orphan.visibility == "private"
    assert [p for p in personas if can_read(personas[p], orphan)] == ["ceo"]


def test_unknown_visibility_is_rejected():
    with pytest.raises(ValueError):
        message_from_dict(
            {
                "doc_id": "x",
                "tenant": "t",
                "source": "email",
                "date": "2000-01-01",
                "sender": "a",
                "body": "b",
                "visibility": "public",
            }
        )


def test_check_raises_on_leak():
    with pytest.raises(AccessViolation):
        check("retriever", ["toy-03"], frozenset({"toy-01"}))
