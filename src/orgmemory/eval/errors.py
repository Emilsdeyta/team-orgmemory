"""Error analysis & blind human faithfulness evaluation for #20 and paper #27.

    python -m orgmemory.eval.errors --predictions runs/<row10_dir>/predictions.jsonl
    python -m orgmemory.eval.errors --faithfulness-prepare m3=runs/row10/predictions.jsonl \\
        --messages data/interim/messages.jsonl --faithfulness-n 50
    python -m orgmemory.eval.errors --faithfulness-score faithfulness_key.jsonl rater_a.jsonl rater_b.jsonl

Groups failed predictions by question type (``standard``, ``changed``, ``unanswerable``, ``trap``)
and by root-cause category (both pipeline-stage errors and ARCHITECTURE §7.5 paper categories),
computes percentages, selects 2-3 anonymized examples per category, and writes:
  * ``results/errors/error_summary.json``
  * ``results/errors/error_breakdown.csv``
  * ``results/errors/error_report.md``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orgmemory.access import load_org_policy
from orgmemory.eval.agreement import cohen_kappa

# Stage-level and ARCHITECTURE §7.5 error categories
CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "retrieval_miss": (
        "Gold/relevant message not retrieved in top-k (e.g. chunk truncation or lexical mismatch)."
    ),
    "supersedes_or_graph_miss": (
        "Changed decision missed because supersedes/thread link was absent or unexpanded."
    ),
    "reranker_confusion": (
        "Gold version was retrieved, but reranker ranked a stale or future version higher."
    ),
    "temporal_resolver_error": (
        "Gold was among top candidates, yet temporal resolver selected stale/future version."
    ),
    "false_refusal": "Answerable question incorrectly refused (`found=False`).",
    "false_answer_on_unanswerable": "Unanswerable question answered instead of abstaining.",
    "llm_hallucination": "Generated answer contains an unsupported claim or uncited fact.",
    "access_leak": "Restricted persona received or cited an unreadable message on a trap/persona query.",
    "trap_answered_from_readable_mail": (
        "Trap question answered from mail the persona may read, instead of not found; no leak."
    ),
    "date_not_stated": "Reference date was implicit or missing in the question (ARCHITECTURE §7.5).",
    "multiple_names_for_person": "One person appeared under several addresses or display names (§7.5).",
    "decision_spread_across_messages": "Decision facts were split across multiple messages (§7.5).",
    "missing_attachment": "Key text existed only in a missing e-mail attachment (§7.5).",
    "residual_spam": "Newsletter, digest, or automated mail left after cleaning (§7.5).",
    "thread_reconstruction_error": "Reply link, thread, or group reconstruction error (§7.5).",
    "date_parsing_error": "QueryPlan or header date parsing error (§7.5).",
    "decision_split_across_groups": (
        "Earlier and later versions sat in separate groups without graph link (§7.5)."
    ),
    "effective_date_ne_message_date": (
        "Effective date stated in prose differed from message send date (§7.5)."
    ),
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


@dataclass(frozen=True)
class Anonymizer:
    """Deterministically redact Enron e-mail addresses and real owner names."""

    email_map: Mapping[str, str]
    name_patterns: tuple[tuple[re.Pattern[str], str], ...]

    @classmethod
    def from_repo(
        cls,
        *,
        org_yaml: Path | None = Path("configs/org.yaml"),
        owner_addresses_json: Path | None = Path("results/enron_stats/owner_addresses.json"),
    ) -> Anonymizer:
        email_map: dict[str, str] = {}
        patterns: list[tuple[re.Pattern[str], str]] = []

        if org_yaml and org_yaml.exists():
            policy = load_org_policy(org_yaml)
            for pid, spec in policy.personas.items():
                alias = spec.alias or f"Persona-{pid}"
                email_map[spec.user_id.lower()] = f"[{alias}]"

        if owner_addresses_json and owner_addresses_json.exists():
            owners = json.loads(owner_addresses_json.read_text(encoding="utf-8"))
            for mailbox, info in owners.items():
                addr = str(info.get("address", "")).lower()
                tag = f"[Person-{hashlib.blake2b(mailbox.encode(), digest_size=3).hexdigest()}]"
                if addr and addr not in email_map:
                    email_map[addr] = tag
                for al in info.get("aliases", ()):
                    if str(al).lower() not in email_map:
                        email_map[str(al).lower()] = tag
                local = addr.split("@")[0] if "@" in addr else ""
                parts = [p for p in local.split(".") if len(p) >= 3]
                if len(parts) >= 2:
                    full = f"{parts[0]} {parts[-1]}"
                    patterns.append((re.compile(rf"\b{re.escape(full)}\b", re.I), email_map[addr]))

        return cls(email_map=email_map, name_patterns=tuple(patterns))

    def scrub(self, text: str) -> str:
        def _repl(match: re.Match[str]) -> str:
            addr = match.group(0).lower()
            if addr in self.email_map:
                return self.email_map[addr]
            h = hashlib.blake2b(addr.encode(), digest_size=3).hexdigest()
            return f"user_{h}@org.anon"

        out = _EMAIL_RE.sub(_repl, text or "")
        for pat, rep in self.name_patterns:
            out = pat.sub(rep, out)
        return out


def is_error(pred: Mapping[str, Any]) -> bool:
    """Return True if a prediction row represents any failure."""
    qtype = pred.get("qtype")
    if pred.get("leak"):
        return True
    if pred.get("unsupported_claim"):
        return True
    if qtype == "trap":
        return bool(pred.get("found") or pred.get("leak"))
    if qtype == "unanswerable":
        return bool(pred.get("found"))
    if not pred.get("found"):
        return True
    if qtype == "changed":
        return pred.get("ta_at_1", 0.0) != 100.0
    if qtype == "standard":
        gold = pred.get("gold_doc_id")
        r5 = pred.get("recall_at_5")
        if r5 is not None and r5 < 100.0:
            return True
        if gold and pred.get("pick_doc_id") and pred.get("pick_doc_id") != gold:
            return True
    return False


def classify_error(
    pred: Mapping[str, Any],
    *,
    manual_overrides: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[str, str] | None:
    """Classify a failed prediction into ``(category, short_explanation)``; None if correct."""
    if not is_error(pred):
        return None

    qid = str(pred.get("qid", ""))
    if manual_overrides and qid in manual_overrides:
        ov = manual_overrides[qid]
        cat = str(ov["category"])
        return cat, str(ov.get("note") or CATEGORY_DESCRIPTIONS.get(cat, cat))

    qtype = str(pred.get("qtype", ""))
    if pred.get("leak") or pred.get("leaked_doc_ids"):
        return (
            "access_leak",
            f"Restricted persona received unreadable message(s) {pred.get('leaked_doc_ids')}.",
        )
    if qtype == "trap" and pred.get("found"):
        # #19 checks every cited and resolved message against the asker's readable set; an answer
        # with nothing outside that set is a wrong answer, not a leak.
        return (
            "trap_answered_from_readable_mail",
            f"Answered from readable message(s) {pred.get('cited_doc_ids')}; nothing unreadable was cited.",
        )
    if qtype == "unanswerable" and pred.get("found"):
        return (
            "false_answer_on_unanswerable",
            f"Abstain gate did not fire; picked {pred.get('pick_doc_id')}.",
        )
    if pred.get("unsupported_claim"):
        return (
            "llm_hallucination",
            "Answer contained claim(s) unsupported by the provided source chunks.",
        )
    if not pred.get("found"):
        r5 = pred.get("recall_at_5")
        if r5 is not None and r5 == 0.0:
            return (
                "retrieval_miss",
                "Relevant document was missing from top-5 retrieved candidates.",
            )
        return (
            "false_refusal",
            "Relevant candidate existed, yet abstain gate/answerer returned not found.",
        )

    ranked = list(pred.get("ranked_doc_ids") or ())
    gold = pred.get("gold_doc_id")
    relevant = set(pred.get("relevant_ids") or ())
    if qtype == "changed":
        if gold and gold not in ranked:
            return (
                "supersedes_or_graph_miss",
                "Target decision version was not surfaced by retrieval + graph expansion.",
            )
        if pred.get("stale_at_1") == 100.0 or pred.get("future_at_1") == 100.0:
            if ranked and ranked[0] == gold:
                return (
                    "temporal_resolver_error",
                    "Gold version ranked first, but resolver picked a stale/future version.",
                )
            return (
                "reranker_confusion",
                "Stale or future version outranked the valid gold version.",
            )
        if not pred.get("pred_changed"):
            return (
                "supersedes_or_graph_miss",
                "Resolver/graph failed to detect the decision change.",
            )
        return ("temporal_resolver_error", "Picked wrong version despite retrieved candidates.")

    if relevant and not (set(ranked[:5]) & relevant):
        return ("retrieval_miss", "Relevant document was not retrieved within top-5.")
    return ("reranker_confusion", "Relevant document was retrieved, but another doc was ranked first.")


def analyze_errors(
    predictions: Sequence[Mapping[str, Any]],
    *,
    manual_overrides: Mapping[str, Mapping[str, str]] | None = None,
    anonymizer: Anonymizer | None = None,
    max_examples: int = 3,
) -> dict[str, Any]:
    """Group failures by ``qtype`` and category, compute shares, and extract anonymized examples."""
    anon = anonymizer or Anonymizer(email_map={}, name_patterns=())
    total = len(predictions)

    by_qtype_total: Counter[str] = Counter()
    by_qtype_err: Counter[str] = Counter()
    by_cat: Counter[str] = Counter()
    examples_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for pred in predictions:
        qt = str(pred.get("qtype", "unknown"))
        by_qtype_total[qt] += 1
        res = classify_error(pred, manual_overrides=manual_overrides)
        if res is None:
            continue
        cat, reason = res
        by_qtype_err[qt] += 1
        by_cat[cat] += 1
        if len(examples_by_cat[cat]) < max_examples:
            examples_by_cat[cat].append(
                {
                    "qid": pred.get("qid"),
                    "qtype": qt,
                    "intent": pred.get("intent"),
                    "question": anon.scrub(str(pred.get("question", ""))),
                    "gold_doc_id": pred.get("gold_doc_id"),
                    "pick_doc_id": pred.get("pick_doc_id"),
                    "answer_preview": anon.scrub(str(pred.get("answer_text", ""))[:240]),
                    "reason": anon.scrub(reason),
                }
            )

    total_errors = sum(by_cat.values())
    qtype_breakdown = {
        qt: {
            "total": by_qtype_total[qt],
            "errors": by_qtype_err[qt],
            "error_rate_pct": round(100.0 * by_qtype_err[qt] / by_qtype_total[qt], 2)
            if by_qtype_total[qt]
            else 0.0,
        }
        for qt in sorted(by_qtype_total)
    }

    categories = [
        {
            "category": cat,
            "description": CATEGORY_DESCRIPTIONS.get(cat, cat),
            "count": cnt,
            "share_of_errors_pct": round(100.0 * cnt / total_errors, 2) if total_errors else 0.0,
            "share_of_total_pct": round(100.0 * cnt / total, 2) if total else 0.0,
            "examples": examples_by_cat[cat],
        }
        for cat, cnt in by_cat.most_common()
    ]

    return {
        "total_predictions": total,
        "total_errors": total_errors,
        "overall_error_rate_pct": round(100.0 * total_errors / total, 2) if total else 0.0,
        "by_qtype": qtype_breakdown,
        "categories": categories,
    }


def write_error_outputs(
    summary: Mapping[str, Any], out_dir: Path = Path("results/errors")
) -> tuple[Path, Path, Path]:
    """Write ``error_summary.json``, ``error_breakdown.csv``, and ``error_report.md``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "error_summary.json"
    csv_path = out_dir / "error_breakdown.csv"
    md_path = out_dir / "error_report.md"

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["category", "count", "share_of_errors_pct", "share_of_total_pct"]
        )
        writer.writeheader()
        for row in summary["categories"]:
            writer.writerow(
                {
                    "category": row["category"],
                    "count": row["count"],
                    "share_of_errors_pct": row["share_of_errors_pct"],
                    "share_of_total_pct": row["share_of_total_pct"],
                }
            )

    lines = [
        "# OrgMemory Error Analysis (#20)",
        "",
        f"Total predictions: **{summary['total_predictions']}** · Total errors: "
        f"**{summary['total_errors']}** ({summary['overall_error_rate_pct']:.1f}%)",
        "",
        "## Errors by Question Type",
        "",
        "| qtype | total | errors | error rate |",
        "|---|---:|---:|---:|",
    ]
    for qt, stats in summary["by_qtype"].items():
        lines.append(f"| {qt} | {stats['total']} | {stats['errors']} | {stats['error_rate_pct']:.1f}% |")

    lines += [
        "",
        "## Error Categories",
        "",
        "| Category | Count | Share of errors | Share of total |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["categories"]:
        lines.append(
            f"| `{row['category']}` | {row['count']} | {row['share_of_errors_pct']:.1f}% | "
            f"{row['share_of_total_pct']:.1f}% |"
        )

    for row in summary["categories"]:
        lines += ["", f"### `{row['category']}` ({row['count']}, {row['share_of_errors_pct']:.1f}%)", ""]
        lines.append(row["description"])
        for ex in row["examples"]:
            lines += [
                "",
                f"- **`{ex['qid']}`** (`{ex['qtype']}`, intent=`{ex['intent']}`): {ex['question']}",
                f"  - gold=`{ex['gold_doc_id']}` · pick=`{ex['pick_doc_id']}`",
                f"  - explanation: {ex['reason']}",
            ]

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return json_path, csv_path, md_path


def _clip_excerpt(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def load_source_excerpts(
    messages_path: str | Path,
    doc_ids: set[str] | Sequence[str],
    anonymizer: Anonymizer,
    *,
    max_chars: int = 1200,
) -> dict[str, str]:
    """Read cited messages from ``messages.jsonl`` and return anonymized excerpts by doc_id."""
    wanted = {str(d) for d in doc_ids}
    excerpts: dict[str, str] = {}
    if not wanted:
        return excerpts
    with open(messages_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row.get("doc_id", ""))
            if doc_id not in wanted or doc_id in excerpts:
                continue
            subject = str(row.get("subject") or "").strip()
            body = str(row.get("body") or row.get("text") or row.get("clean_text") or "").strip()
            parts = [f"Subject: {subject}"] if subject else []
            if body:
                parts.append(body)
            raw = " ".join(" ".join(parts).split())
            excerpts[doc_id] = _clip_excerpt(anonymizer.scrub(raw), max_chars)
            if len(excerpts) == len(wanted):
                break
    return excerpts


def prepare_faithfulness_blind_sheets(
    system_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    out_dir: Path,
    *,
    n_per_system: int = 50,
    seed: int = 42,
    anonymizer: Anonymizer | None = None,
    source_excerpts: Mapping[str, str] | None = None,
) -> tuple[Path, Path, Path]:
    """Sample, shuffle, and blind N answers per system for two independent human raters (#20)."""
    anon = anonymizer or Anonymizer(email_map={}, name_patterns=())
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    for sys_name in sorted(system_predictions):
        rows = [r for r in system_predictions[sys_name] if r.get("found")]
        sample = rows if len(rows) <= n_per_system else rng.sample(rows, n_per_system)
        for r in sample:
            cited_ids = list(dict.fromkeys(str(d) for d in (r.get("cited_doc_ids") or ())))
            sources = [
                {"doc_id": doc_id, "excerpt": source_excerpts[doc_id]}
                for doc_id in cited_ids
                if source_excerpts and doc_id in source_excerpts
            ]
            pool.append(
                {
                    "system": sys_name,
                    "qid": r["qid"],
                    "question": anon.scrub(str(r.get("question", ""))),
                    "answer_text": anon.scrub(str(r.get("answer_text", ""))),
                    "cited_doc_ids": cited_ids,
                    "sources": sources,
                }
            )
    rng.shuffle(pool)

    out_dir.mkdir(parents=True, exist_ok=True)
    key_path = out_dir / "faithfulness_key.jsonl"
    sheet_md = out_dir / "faithfulness_blind.md"
    template_jsonl = out_dir / "faithfulness_blind_items.jsonl"

    lines = [
        f"# Blind human faithfulness evaluation ({len(pool)} answers)",
        "",
        "Mark whether every claim in the answer is supported by its cited sources (yes / no).",
        "",
    ]
    with (
        open(key_path, "w", encoding="utf-8", newline="\n") as fk,
        open(template_jsonl, "w", encoding="utf-8", newline="\n") as ft,
    ):
        for idx, item in enumerate(pool, 1):
            item_id = f"FAITH-{idx:03d}"
            fk.write(json.dumps({"item_id": item_id, **item}, ensure_ascii=False) + "\n")
            ft.write(
                json.dumps(
                    {
                        "item_id": item_id,
                        "qid": item["qid"],
                        "question": item["question"],
                        "answer_text": item["answer_text"],
                        "cited_doc_ids": item["cited_doc_ids"],
                        "sources": item["sources"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            lines += [
                f"## {idx}. `{item_id}`",
                f"- **Question:** {item['question']}",
                f"- **Answer:** {item['answer_text']}",
                f"- **Cited docs:** `{item['cited_doc_ids']}`",
            ]
            if item["sources"]:
                lines.append("- **Cited source excerpts:**")
                for source in item["sources"]:
                    lines.append(f"  - `{source['doc_id']}`: {source['excerpt']}")
            lines += [
                "- [ ] faithful (no unsupported claim)  - [ ] unsupported claim present",
                "",
            ]
    sheet_md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return key_path, template_jsonl, sheet_md


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rater_labels(path: Path) -> dict[str, str]:
    """item_id -> "yes"/"no". `faithful` must be a JSON boolean: a blank or a "no" string is never yes."""
    labels = {}
    for row in _read_jsonl_rows(path):
        if not isinstance(row.get("faithful"), bool):
            raise ValueError(
                f"{path}: {row.get('item_id')} has faithful={row.get('faithful')!r}, expected true or false"
            )
        labels[row["item_id"]] = "yes" if row["faithful"] else "no"
    return labels


def score_faithfulness_agreement(
    key_path: Path,
    rater_a_path: Path,
    rater_b_path: Path,
) -> dict[str, Any]:
    """Compute per-system faithfulness rate and inter-rater Cohen's kappa."""
    key = {row["item_id"]: row["system"] for row in _read_jsonl_rows(key_path)}
    ra = _rater_labels(rater_a_path)
    rb = _rater_labels(rater_b_path)
    shared = sorted(set(key) & set(ra) & set(rb))
    if not shared:
        raise ValueError("no overlapping faithfulness items across key and both raters")

    kappa = cohen_kappa([ra[k] for k in shared], [rb[k] for k in shared])
    by_sys: dict[str, list[bool]] = defaultdict(list)
    for k in shared:
        by_sys[key[k]].append(ra[k] == "yes" and rb[k] == "yes")

    return {
        "n_items": len(shared),
        "cohen_kappa": kappa,
        "faithfulness_by_system_pct": {
            sys_name: round(100.0 * sum(vals) / len(vals), 2) for sys_name, vals in sorted(by_sys.items())
        },
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _parse_system_predictions(specs: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    systems: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"expected SYSTEM=PREDICTIONS, got {spec!r}")
        name, path = spec.split("=", 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"expected SYSTEM=PREDICTIONS, got {spec!r}")
        if name in systems:
            raise ValueError(f"duplicate system name: {name!r}")
        systems[name] = load_jsonl(path)
    return systems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions", help="predictions.jsonl from #19 row 10")
    ap.add_argument("--overrides", help="optional manual §7.5 category overrides JSONL")
    ap.add_argument("--org", default="configs/org.yaml")
    ap.add_argument("--owners", default="results/enron_stats/owner_addresses.json")
    ap.add_argument("--out-dir", default="results/errors")
    ap.add_argument("--max-examples", type=int, default=3)
    ap.add_argument(
        "--faithfulness-prepare",
        nargs="+",
        action="extend",
        metavar="SYSTEM=PREDICTIONS",
        help="prepare blind faithfulness sheets for one or more system=predictions.jsonl files",
    )
    ap.add_argument(
        "--faithfulness-score",
        nargs=3,
        metavar=("KEY", "RATER_A", "RATER_B"),
        help="score two rater JSONL files against faithfulness_key.jsonl and print JSON",
    )
    ap.add_argument(
        "--messages",
        help="optional messages.jsonl; when given, cited anonymized source excerpts are included",
    )
    ap.add_argument("--faithfulness-n", type=int, default=50, help="answers to sample per system")
    args = ap.parse_args(argv)

    modes = [bool(args.predictions), bool(args.faithfulness_prepare), bool(args.faithfulness_score)]
    if sum(modes) != 1:
        ap.error("choose exactly one of --predictions, --faithfulness-prepare, --faithfulness-score")

    if args.faithfulness_score:
        key_path, rater_a_path, rater_b_path = map(Path, args.faithfulness_score)
        result = score_faithfulness_agreement(key_path, rater_a_path, rater_b_path)
        print(json.dumps(result, indent=2))
        return 0

    anon = Anonymizer.from_repo(
        org_yaml=Path(args.org) if args.org else None,
        owner_addresses_json=Path(args.owners) if args.owners else None,
    )
    if args.faithfulness_prepare:
        try:
            system_predictions = _parse_system_predictions(args.faithfulness_prepare)
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
        source_excerpts = None
        if args.messages:
            cited_ids = {
                str(doc_id)
                for rows in system_predictions.values()
                for row in rows
                if row.get("found")
                for doc_id in (row.get("cited_doc_ids") or ())
            }
            try:
                source_excerpts = load_source_excerpts(args.messages, cited_ids, anon)
            except OSError as exc:
                ap.error(str(exc))
        key_path, items_path, sheet_path = prepare_faithfulness_blind_sheets(
            system_predictions,
            Path(args.out_dir),
            n_per_system=args.faithfulness_n,
            anonymizer=anon,
            source_excerpts=source_excerpts,
        )
        print(
            json.dumps(
                {
                    "key": str(key_path),
                    "items": str(items_path),
                    "sheet": str(sheet_path),
                    "n_items": len(_read_jsonl_rows(key_path)),
                },
                indent=2,
            )
        )
        return 0

    preds = load_jsonl(args.predictions)
    overrides = (
        {str(r["qid"]): r for r in load_jsonl(args.overrides)} if args.overrides else None
    )
    summary = analyze_errors(
        preds,
        manual_overrides=overrides,
        anonymizer=anon,
        max_examples=args.max_examples,
    )
    write_error_outputs(summary, Path(args.out_dir))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
