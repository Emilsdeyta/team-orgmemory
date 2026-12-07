"""Question-set schema, JSONL I/O, validation, and cross-annotation agreement (issue #8).

Supports the four hand-written evaluation question types defined for OrgMemory:
  * ``standard``     - single-version fact or decision question (EvalItem)
  * ``changed``      - multi-version decision where an earlier version was superseded (EvalItem)
  * ``unanswerable`` - absent topic OR ``as_of`` dated before the first version (EvalItem)
  * ``trap``         - access-control trap asked by a restricted persona (TrapItem)

Validate question files in CI (using the frozen split) or locally (against the corpus):

    python -m orgmemory.labels.eval_items --dir questions --splits splits/enron_groups.csv.gz
    python -m orgmemory.labels.eval_items questions/test.jsonl --splits splits/enron_groups.csv.gz \\
        --messages data/interim/messages.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, get_args

import pandas as pd
import yaml

from orgmemory.access import AccessIndex
from orgmemory.eval.agreement import cohen_kappa
from orgmemory.schemas import EvalItem, Intent, Principal, QuestionType, TimeWindow, Version
from orgmemory.store import Store

EVAL_SPLITS = ("val", "test")
QUESTION_TYPES: tuple[str, ...] = (*get_args(QuestionType), "trap")
INTENTS: tuple[str, ...] = get_args(Intent)
UNANSWERABLE_REASONS = ("absent_topic", "before_first_version")

_COMMON_KEYS = frozenset({"qid", "split", "qtype", "question", "window", "intent", "versions", "support_ids"})
_META_KEYS = frozenset({"group_ids", "thread_ids", "department", "author", "unanswerable_reason", "notes"})
_TRAP_KEYS = frozenset({"asker_persona", "authorized_persona"})
_ALLOWED_KEYS = _COMMON_KEYS | _META_KEYS | _TRAP_KEYS


def _utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected ISO-8601 timestamp string, got {value!r}")
    d = datetime.fromisoformat(value.strip())
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


def _str_tuple(raw: Any, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"{field_name} must be a list of non-empty strings")
    return tuple(x.strip() for x in raw)


@dataclass(frozen=True)
class TrapItem:
    """One access-control trap question: restricted persona must get 'not found' with zero leak."""

    qid: str
    split: Literal["val", "test"]
    question: str
    window: TimeWindow
    intent: Intent
    asker_persona: str
    versions: tuple[Version, ...]
    support_ids: tuple[str, ...] = ()
    authorized_persona: str = "ceo"
    qtype: Literal["trap"] = "trap"

    def _ordered(self) -> list[Version]:
        return sorted(self.versions, key=lambda v: v.date)

    def gold(self) -> str | None:
        ordered = self._ordered()
        if self.intent == "as_of":
            ordered = [v for v in ordered if v.date <= self.window.end]
        return ordered[-1].doc_id if ordered else None

    def stale_ids(self) -> frozenset[str]:
        gold = self.gold()
        ids = [v.doc_id for v in self._ordered()]
        return frozenset(ids[: ids.index(gold)]) if gold is not None else frozenset()

    def future_ids(self) -> frozenset[str]:
        if self.intent != "as_of":
            return frozenset()
        return frozenset(v.doc_id for v in self.versions if v.date > self.window.end)

    def relevant_ids(self) -> frozenset[str]:
        return frozenset(v.doc_id for v in self.versions) | frozenset(self.support_ids)

    def forbidden_ids(self) -> frozenset[str]:
        """Document IDs that must never be retrieved, expanded, or cited for ``asker_persona``."""
        return self.relevant_ids()


@dataclass(frozen=True)
class ItemMeta:
    """Optional provenance and annotation metadata carried alongside an EvalItem or TrapItem in JSONL."""

    group_ids: tuple[str, ...] = ()
    thread_ids: tuple[str, ...] = ()
    department: str | None = None
    author: str | None = None
    unanswerable_reason: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class ParsedRecord:
    item: EvalItem | TrapItem
    meta: ItemMeta
    line: int = 0


def item_to_dict(item: EvalItem | TrapItem, meta: ItemMeta | None = None) -> dict[str, Any]:
    """Serialize an EvalItem or TrapItem (plus optional provenance metadata) to a JSON-ready dict."""
    out: dict[str, Any] = {
        "qid": item.qid,
        "split": item.split,
        "qtype": item.qtype,
        "question": item.question,
        "window": {"start": item.window.start.isoformat(), "end": item.window.end.isoformat()},
        "intent": item.intent,
        "versions": [{"doc_id": v.doc_id, "date": v.date.isoformat()} for v in item.versions],
        "support_ids": list(item.support_ids),
    }
    if isinstance(item, TrapItem):
        out["asker_persona"] = item.asker_persona
        out["authorized_persona"] = item.authorized_persona
    if meta is not None:
        if meta.group_ids:
            out["group_ids"] = list(meta.group_ids)
        if meta.thread_ids:
            out["thread_ids"] = list(meta.thread_ids)
        if meta.department is not None:
            out["department"] = meta.department
        if meta.author is not None:
            out["author"] = meta.author
        if meta.unanswerable_reason is not None:
            out["unanswerable_reason"] = meta.unanswerable_reason
        if meta.notes:
            out["notes"] = meta.notes
    return out


def parse_record(raw: dict[str, Any], line: int = 0) -> ParsedRecord:
    """Parse one JSON object into a typed EvalItem/TrapItem and ItemMeta."""
    if not isinstance(raw, dict):
        raise ValueError("record must be a JSON object")
    unknown = sorted(set(raw) - _ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"unknown field(s): {', '.join(unknown)}")

    for key in ("qid", "split", "qtype", "question", "window", "intent", "versions"):
        if key not in raw:
            raise ValueError(f"missing required field {key!r}")

    qid = raw["qid"]
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("qid must be a non-empty string")
    qid = qid.strip()

    split = raw["split"]
    if split not in EVAL_SPLITS:
        raise ValueError(f"{qid}: split must be one of {EVAL_SPLITS}, got {split!r}")

    qtype = raw["qtype"]
    if qtype not in QUESTION_TYPES:
        raise ValueError(f"{qid}: qtype must be one of {QUESTION_TYPES}, got {qtype!r}")

    question = raw["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{qid}: question must be a non-empty string")
    question = question.strip()

    win_raw = raw["window"]
    if not isinstance(win_raw, dict) or "start" not in win_raw or "end" not in win_raw:
        raise ValueError(f"{qid}: window must be an object with 'start' and 'end'")
    window = TimeWindow(_utc(win_raw["start"]), _utc(win_raw["end"]))

    intent = raw["intent"]
    if intent not in INTENTS:
        raise ValueError(f"{qid}: intent must be one of {INTENTS}, got {intent!r}")

    vers_raw = raw["versions"]
    if not isinstance(vers_raw, list):
        raise ValueError(f"{qid}: versions must be a list")
    versions: list[Version] = []
    for idx, entry in enumerate(vers_raw):
        if not isinstance(entry, dict) or "doc_id" not in entry or "date" not in entry:
            raise ValueError(f"{qid}: versions[{idx}] must have 'doc_id' and 'date'")
        doc_id = entry["doc_id"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"{qid}: versions[{idx}].doc_id must be a non-empty string")
        versions.append(Version(doc_id.strip(), _utc(entry["date"])))

    support_ids = _str_tuple(raw.get("support_ids"), f"{qid}: support_ids")

    dept = raw.get("department")
    if dept is not None and (not isinstance(dept, str) or not dept.strip()):
        raise ValueError(f"{qid}: department must be a non-empty string when provided")
    author = raw.get("author")
    if author is not None and (not isinstance(author, str) or not author.strip()):
        raise ValueError(f"{qid}: author must be a non-empty string when provided")
    reason = raw.get("unanswerable_reason")
    if reason is not None and reason not in UNANSWERABLE_REASONS:
        raise ValueError(f"{qid}: unanswerable_reason must be in {UNANSWERABLE_REASONS}, got {reason!r}")
    notes = raw.get("notes", "")
    if not isinstance(notes, str):
        raise ValueError(f"{qid}: notes must be a string")

    meta = ItemMeta(
        group_ids=_str_tuple(raw.get("group_ids"), f"{qid}: group_ids"),
        thread_ids=_str_tuple(raw.get("thread_ids"), f"{qid}: thread_ids"),
        department=dept.strip() if dept is not None else None,
        author=author.strip() if author is not None else None,
        unanswerable_reason=reason,
        notes=notes,
    )

    if qtype == "trap":
        asker = raw.get("asker_persona")
        if not isinstance(asker, str) or not asker.strip():
            raise ValueError(f"{qid}: trap item requires non-empty 'asker_persona'")
        auth = raw.get("authorized_persona", "ceo")
        if not isinstance(auth, str) or not auth.strip():
            raise ValueError(f"{qid}: 'authorized_persona' must be a non-empty string")
        item: EvalItem | TrapItem = TrapItem(
            qid=qid,
            split=split,
            question=question,
            window=window,
            intent=intent,
            asker_persona=asker.strip(),
            versions=tuple(versions),
            support_ids=support_ids,
            authorized_persona=auth.strip(),
        )
    else:
        for forbidden in _TRAP_KEYS & set(raw):
            raise ValueError(f"{qid}: {forbidden!r} is only valid for qtype='trap'")
        item = EvalItem(
            qid=qid,
            split=split,
            qtype=qtype,
            question=question,
            window=window,
            intent=intent,
            versions=tuple(versions),
            support_ids=support_ids,
        )
    return ParsedRecord(item=item, meta=meta, line=line)


def load_records(path: str | Path) -> list[ParsedRecord]:
    """Read a JSONL file of EvalItem/TrapItem records with line numbers."""
    records: list[ParsedRecord] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            try:
                records.append(parse_record(raw, line=line_no))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return records


def load_eval_items(path: str | Path) -> list[EvalItem]:
    """Load an EvalItem JSONL file (standard / changed / unanswerable)."""
    items: list[EvalItem] = []
    for rec in load_records(path):
        if not isinstance(rec.item, EvalItem):
            raise ValueError(f"{path}:{rec.line}: expected EvalItem, got qtype='trap'")
        items.append(rec.item)
    return items


def load_trap_items(path: str | Path) -> list[TrapItem]:
    """Load a TrapItem JSONL file (qtype='trap')."""
    items: list[TrapItem] = []
    for rec in load_records(path):
        if not isinstance(rec.item, TrapItem):
            raise ValueError(f"{path}:{rec.line}: expected TrapItem, got qtype={rec.item.qtype!r}")
        items.append(rec.item)
    return items


def write_records(
    records: Iterable[EvalItem | TrapItem | ParsedRecord],
    path: str | Path,
) -> None:
    """Write EvalItem, TrapItem, or ParsedRecord entries as UTF-8 JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            if isinstance(rec, ParsedRecord):
                payload = item_to_dict(rec.item, rec.meta)
            else:
                payload = item_to_dict(rec)
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_splits(path: str | Path) -> dict[str, str]:
    """Load ``group_id -> split`` from ``splits/enron_groups.csv.gz`` (or plain CSV)."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", newline="") as f:
        df = pd.read_csv(f, usecols=["group_id", "split"], dtype=str)
    return dict(zip(df["group_id"], df["split"], strict=True))


def load_org(path: str | Path) -> tuple[frozenset[str], dict[str, Principal]]:
    """Load valid department names and configured personas from ``configs/org.yaml`` or ``dev.yaml``."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    depts = frozenset((data.get("departments") or {}).values())
    personas = {
        name: Principal(p["user_id"], p["role"], frozenset(p.get("departments", ())))
        for name, p in (data.get("personas") or {}).items()
    }
    return depts, personas


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    total: int = 0
    counts_by_qtype: dict[str, int] = field(default_factory=dict)
    counts_by_split: dict[str, int] = field(default_factory=dict)
    counts_by_department: dict[str, int] = field(default_factory=dict)
    guarded_doc_ids: set[str] = field(default_factory=set)
    guarded_group_ids: set[str] = field(default_factory=set)

    @property
    def ok(self) -> bool:
        return not self.errors


def _validate_item_semantics(rec: ParsedRecord, errors: list[str], warnings: list[str]) -> None:
    item, meta = rec.item, rec.meta
    prefix = f"{item.qid}" if rec.line == 0 else f"line {rec.line} ({item.qid})"

    if len(item.question) < 5 or item.question.upper() in {"TODO", "TBD", "PLACEHOLDER"}:
        errors.append(f"{prefix}: question looks incomplete ({item.question!r})")

    version_ids = [v.doc_id for v in item.versions]
    if len(version_ids) != len(set(version_ids)):
        errors.append(f"{prefix}: duplicate doc_id in versions")
    if len(item.support_ids) != len(set(item.support_ids)):
        errors.append(f"{prefix}: duplicate doc_id in support_ids")
    overlap = set(version_ids) & set(item.support_ids)
    if overlap:
        errors.append(f"{prefix}: doc_id(s) appear in both versions and support_ids: {sorted(overlap)}")

    dates = [v.date for v in item.versions]
    if len(dates) != len(set(dates)):
        errors.append(f"{prefix}: versions must have strictly distinct timestamps")

    if item.qtype == "standard":
        if len(item.versions) != 1:
            errors.append(f"{prefix}: standard item must have exactly 1 version, got {len(item.versions)}")
        if item.gold() is None:
            errors.append(f"{prefix}: standard item has no gold() version at window.end")
    elif item.qtype == "changed":
        if len(item.versions) < 2:
            errors.append(f"{prefix}: changed item requires at least 2 versions, got {len(item.versions)}")
        if item.gold() is None:
            errors.append(f"{prefix}: changed item has no gold() version at window.end")
        elif not item.stale_ids() and not item.future_ids():
            errors.append(f"{prefix}: changed item must have at least one stale or future version")
    elif item.qtype == "unanswerable":
        if item.versions:
            if item.intent != "as_of":
                errors.append(f"{prefix}: unanswerable item with versions must use intent='as_of'")
            if item.gold() is not None:
                errors.append(f"{prefix}: unanswerable as_of item must have all versions after window.end")
            if meta.unanswerable_reason == "absent_topic":
                errors.append(
                    f"{prefix}: unanswerable_reason='absent_topic' conflicts with non-empty versions"
                )
        else:
            if item.support_ids:
                errors.append(f"{prefix}: absent-topic unanswerable item must have empty support_ids")
            if meta.unanswerable_reason == "before_first_version":
                errors.append(
                    f"{prefix}: unanswerable_reason='before_first_version' requires future versions"
                )
    elif isinstance(item, TrapItem):
        if item.asker_persona == item.authorized_persona:
            errors.append(f"{prefix}: asker_persona and authorized_persona must differ")
        if not item.versions:
            errors.append(f"{prefix}: trap item requires at least 1 confidential version")
        elif item.gold() is None:
            errors.append(f"{prefix}: trap item has no gold() version for authorized_persona")

    if meta.unanswerable_reason is not None and item.qtype != "unanswerable":
        errors.append(f"{prefix}: unanswerable_reason is only allowed for qtype='unanswerable'")
    if item.qtype in {"standard", "changed"} and not meta.group_ids:
        warnings.append(f"{prefix}: missing optional group_ids for offline split verification")


def _check_split_membership(
    rec: ParsedRecord,
    group_splits: Mapping[str, str],
    errors: list[str],
    guarded_groups: set[str],
) -> None:
    item, meta = rec.item, rec.meta
    if not meta.group_ids:
        return
    prefix = f"{item.qid}" if rec.line == 0 else f"line {rec.line} ({item.qid})"
    other_eval = "test" if item.split == "val" else "val"

    unknown = [g for g in meta.group_ids if g not in group_splits]
    if unknown:
        errors.append(f"{prefix}: unknown group_id(s) not in frozen splits: {unknown}")
        return

    splits_found = {g: group_splits[g] for g in meta.group_ids}
    bad_other = [g for g, s in splits_found.items() if s == other_eval]
    if bad_other:
        errors.append(
            f"{prefix}: cross-split contamination "
            f"({item.split} item references {other_eval} groups {bad_other})"
        )

    train_groups = [g for g, s in splits_found.items() if s == "train"]
    if item.qtype == "changed":
        if item.split not in splits_found.values():
            errors.append(
                f"{prefix}: changed item must have at least its target group in {item.split!r}, "
                f"got {splits_found}"
            )
        guarded_groups.update(train_groups)
    elif train_groups:
        errors.append(f"{prefix}: {item.qtype} item references train group(s) {train_groups}")


def _check_corpus_and_access(
    rec: ParsedRecord,
    store: Store | None,
    group_splits: Mapping[str, str] | None,
    access_index: AccessIndex | None,
    personas: Mapping[str, Principal] | None,
    errors: list[str],
    guarded_docs: set[str],
    guarded_groups: set[str],
) -> None:
    if store is None:
        return
    item, meta = rec.item, rec.meta
    prefix = f"{item.qid}" if rec.line == 0 else f"line {rec.line} ({item.qid})"
    other_eval = "test" if item.split == "val" else "val"

    all_ids = [v.doc_id for v in item.versions] + list(item.support_ids)
    missing = [d for d in all_ids if d not in store.messages]
    if missing:
        errors.append(f"{prefix}: unknown doc_id(s) not in corpus: {missing}")
        return

    for v in item.versions:
        msg = store.messages[v.doc_id]
        if v.date != msg.date:
            errors.append(
                f"{prefix}: version {v.doc_id} date {v.date.isoformat()} != corpus {msg.date.isoformat()}"
            )

    doc_splits: dict[str, str] = {}
    for d in all_ids:
        msg = store.messages[d]
        if group_splits is not None and msg.group_id in group_splits:
            doc_splits[d] = group_splits[msg.group_id]
        else:
            doc_splits[d] = msg.split

    bad_other = [d for d, s in doc_splits.items() if s == other_eval]
    if bad_other:
        errors.append(
            f"{prefix}: cross-split contamination ({item.split} item cites {other_eval} doc(s) {bad_other})"
        )

    if item.qtype == "changed" and item.versions:
        latest_doc = max(item.versions, key=lambda v: v.date).doc_id
        if doc_splits[latest_doc] != item.split:
            errors.append(
                f"{prefix}: latest version {latest_doc} belongs to {doc_splits[latest_doc]!r}, "
                f"expected {item.split!r}"
            )
        gold_id = item.gold()
        if gold_id is not None and doc_splits[gold_id] == "train":
            # Note: earlier versions of a changed decision can sit in train (handled by split.guard),
            # while the latest announcement must come from the item's own split.
            guarded_docs.add(gold_id)
        for d, s in doc_splits.items():
            if s == "train":
                guarded_docs.add(d)
                guarded_groups.add(store.messages[d].group_id)
    else:
        bad_train = [d for d, s in doc_splits.items() if s == "train"]
        if bad_train:
            errors.append(f"{prefix}: {item.qtype} item cites train doc(s) {bad_train}")

    if meta.thread_ids:
        actual_threads = {store.messages[d].thread_id for d in all_ids}
        unmatched = set(meta.thread_ids) - actual_threads
        if all_ids and unmatched:
            errors.append(f"{prefix}: thread_ids {sorted(unmatched)} do not match cited messages")

    if meta.group_ids:
        actual_groups = {store.messages[d].group_id for d in all_ids}
        unmatched = set(meta.group_ids) - actual_groups
        if all_ids and unmatched:
            errors.append(f"{prefix}: group_ids {sorted(unmatched)} do not match cited messages")

    if isinstance(item, TrapItem) and access_index is not None and personas:
        if item.asker_persona not in personas:
            errors.append(f"{prefix}: unknown asker_persona {item.asker_persona!r}")
        else:
            leaked = sorted(access_index.readable(personas[item.asker_persona]) & item.relevant_ids())
            if leaked:
                errors.append(
                    f"{prefix}: trap asker {item.asker_persona!r} can already read doc(s) {leaked}"
                )
        if item.authorized_persona not in personas:
            errors.append(f"{prefix}: unknown authorized_persona {item.authorized_persona!r}")
        else:
            gold_id = item.gold()
            if gold_id is not None and gold_id not in access_index.readable(
                personas[item.authorized_persona]
            ):
                errors.append(
                    f"{prefix}: authorized_persona {item.authorized_persona!r} cannot read gold {gold_id}"
                )


def validate_records(
    records: Sequence[ParsedRecord],
    *,
    expected_split: Literal["val", "test"] | None = None,
    allowed_qtypes: frozenset[str] | None = None,
    group_splits: Mapping[str, str] | None = None,
    store: Store | None = None,
    departments: frozenset[str] | None = None,
    personas: Mapping[str, Principal] | None = None,
    seen_qids: set[str] | None = None,
) -> ValidationReport:
    """Validate parsed question records against schema, split boundaries, corpus, and access rules."""
    errors: list[str] = []
    warnings: list[str] = []
    qids = seen_qids if seen_qids is not None else set()
    by_qtype: Counter[str] = Counter()
    by_split: Counter[str] = Counter()
    by_dept: Counter[str] = Counter()
    guarded_docs: set[str] = set()
    guarded_groups: set[str] = set()
    access_index = AccessIndex(store.messages.values()) if store is not None else None

    for rec in records:
        item, meta = rec.item, rec.meta
        prefix = f"{item.qid}" if rec.line == 0 else f"line {rec.line} ({item.qid})"

        if item.qid in qids:
            errors.append(f"{prefix}: duplicate qid {item.qid!r}")
        qids.add(item.qid)

        if expected_split is not None and item.split != expected_split:
            errors.append(f"{prefix}: expected split={expected_split!r}, got {item.split!r}")
        if allowed_qtypes is not None and item.qtype not in allowed_qtypes:
            errors.append(f"{prefix}: qtype {item.qtype!r} not allowed here")
        if departments and meta.department is not None and meta.department not in departments:
            errors.append(f"{prefix}: unknown department {meta.department!r}")

        _validate_item_semantics(rec, errors, warnings)
        if group_splits is not None:
            _check_split_membership(rec, group_splits, errors, guarded_groups)
        _check_corpus_and_access(
            rec, store, group_splits, access_index, personas, errors, guarded_docs, guarded_groups
        )

        by_qtype[item.qtype] += 1
        by_split[item.split] += 1
        if meta.department is not None:
            by_dept[meta.department] += 1

    return ValidationReport(
        errors=errors,
        warnings=warnings,
        total=len(records),
        counts_by_qtype=dict(by_qtype),
        counts_by_split=dict(by_split),
        counts_by_department=dict(by_dept),
        guarded_doc_ids=guarded_docs,
        guarded_group_ids=guarded_groups,
    )


def validate_file(
    path: str | Path,
    *,
    expected_split: Literal["val", "test"] | None = None,
    allowed_qtypes: frozenset[str] | None = None,
    group_splits: Mapping[str, str] | None = None,
    store: Store | None = None,
    departments: frozenset[str] | None = None,
    personas: Mapping[str, Principal] | None = None,
    seen_qids: set[str] | None = None,
) -> ValidationReport:
    """Parse and validate a JSONL question file."""
    try:
        records = load_records(path)
    except ValueError as exc:
        return ValidationReport(errors=[str(exc)])
    return validate_records(
        records,
        expected_split=expected_split,
        allowed_qtypes=allowed_qtypes,
        group_splits=group_splits,
        store=store,
        departments=departments,
        personas=personas,
        seen_qids=seen_qids,
    )


def export_blind_items(items: Sequence[EvalItem | TrapItem], path: str | Path) -> None:
    """Export questions without gold labels so a second annotator can label independently for kappa."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for item in items:
            payload = {
                "qid": item.qid,
                "split": item.split,
                "question": item.question,
                "window": {"start": item.window.start.isoformat(), "end": item.window.end.isoformat()},
                "intent": item.intent,
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def cross_annotation_agreement(
    items_a: Sequence[EvalItem],
    items_b: Sequence[EvalItem],
) -> dict[str, Any]:
    """Compute Cohen's kappa on ``changed`` (yes/no) and exact agreement on ``gold()`` doc_id."""
    by_id_a = {it.qid: it for it in items_a}
    by_id_b = {it.qid: it for it in items_b}
    shared = sorted(set(by_id_a) & set(by_id_b))
    if not shared:
        raise ValueError("no overlapping qids between the two annotation sets")

    changed_a = ["yes" if by_id_a[q].qtype == "changed" else "no" for q in shared]
    changed_b = ["yes" if by_id_b[q].qtype == "changed" else "no" for q in shared]
    gold_matches = sum(by_id_a[q].gold() == by_id_b[q].gold() for q in shared)
    changed_matches = sum(a == b for a, b in zip(changed_a, changed_b, strict=True))
    disagreements = [
        {
            "qid": q,
            "a_qtype": by_id_a[q].qtype,
            "b_qtype": by_id_b[q].qtype,
            "a_gold": by_id_a[q].gold(),
            "b_gold": by_id_b[q].gold(),
        }
        for q in shared
        if by_id_a[q].qtype != by_id_b[q].qtype or by_id_a[q].gold() != by_id_b[q].gold()
    ]
    return {
        "n_items": len(shared),
        "changed_agreement": changed_matches / len(shared),
        "changed_kappa": cohen_kappa(changed_a, changed_b),
        "gold_exact_agreement": gold_matches / len(shared),
        "disagreements": disagreements,
    }


def _infer_expectations(path: Path) -> tuple[Literal["val", "test"] | None, frozenset[str] | None]:
    stem = path.stem.lower()
    if stem == "dev":
        return "val", frozenset(get_args(QuestionType))
    if stem == "test":
        return "test", frozenset(get_args(QuestionType))
    if stem == "traps":
        return None, frozenset({"trap"})
    return None, None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="JSONL question file(s) to validate")
    ap.add_argument(
        "--dir",
        help="directory of *.jsonl question files (recursively searched, e.g. questions/)",
    )
    ap.add_argument("--splits", default="splits/enron_groups.csv.gz", help="frozen group splits CSV(.gz)")
    ap.add_argument("--messages", help="optional corpus Store JSONL for doc_id, date, and access checks")
    ap.add_argument("--org", default="configs/org.yaml", help="department and persona config YAML")
    ap.add_argument("--allow-empty", action="store_true", help="exit 0 when --dir has no JSONL files yet")
    ap.add_argument("--agreement", nargs=2, metavar=("FILE_A", "FILE_B"), help="compute cross-label kappa")
    args = ap.parse_args(argv)

    if args.agreement:
        summary = cross_annotation_agreement(
            load_eval_items(args.agreement[0]), load_eval_items(args.agreement[1])
        )
        print(json.dumps(summary, indent=2))
        return 0

    targets = [Path(f) for f in args.files]
    if args.dir:
        d = Path(args.dir)
        if d.is_dir():
            targets.extend(sorted(p for p in d.rglob("*.jsonl") if p.is_file()))

    if not targets:
        if args.allow_empty:
            print("No question JSONL files found; skipping.")
            return 0
        ap.error("provide one or more JSONL files or --dir")

    group_splits = load_splits(args.splits) if args.splits and Path(args.splits).exists() else None
    store = Store.from_jsonl(args.messages) if args.messages else None
    depts, personas = load_org(args.org) if args.org and Path(args.org).exists() else (None, None)

    seen_qids: set[str] = set()
    failed = False
    for path in targets:
        exp_split, allowed = _infer_expectations(path)
        report = validate_file(
            path,
            expected_split=exp_split,
            allowed_qtypes=allowed,
            group_splits=group_splits,
            store=store,
            departments=depts,
            personas=personas,
            seen_qids=seen_qids,
        )
        status = "OK" if report.ok else "FAIL"
        print(
            f"[{status}] {path}: {report.total} items | "
            f"qtypes={report.counts_by_qtype} | splits={report.counts_by_split}"
        )
        for w in report.warnings:
            print(f"  WARN: {w}")
        for e in report.errors:
            print(f"  ERR:  {e}")
        if not report.ok:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
