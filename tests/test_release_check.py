"""Unit tests for numeric boundary checks and document consistency in release_check (#30)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "release_check.py"
_SPEC = importlib.util.spec_from_file_location("release_check", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_release_check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_release_check)

_has_number = _release_check._has_number
check_document_consistency = _release_check.check_document_consistency
check_makefile_targets = _release_check.check_makefile_targets
check_split_integrity = _release_check.check_split_integrity


def test_has_number_respects_numeric_boundaries():
    assert _has_number("Total test items: 250.", 250)
    assert not _has_number("Total test items: 250.", 50)
    assert _has_number("50 dev and 250 test items.", 50)
    assert not _has_number("Kept 111,539 messages.", 111)
    assert not _has_number("Kept 111,539 messages.", 539)
    assert _has_number("Kept 111,539 messages.", 111539)
    assert _has_number("Kept 111 539 messages.", 111539)
    assert not _has_number("Threshold 50.5.", 50)


def test_repo_release_checks_pass():
    assert check_split_integrity()["ok"] is True
    doc = check_document_consistency()
    assert doc["ok"] is True, doc["mismatches"]
    mk = check_makefile_targets()
    assert mk["ok"] is True, mk["missing"]
