"""Read the CMU Enron e-mail corpus (May 7, 2015 version).

Two input formats give the same messages:
  * the extracted ``maildir/`` tree from enron_mail_20150507.tar.gz
  * the single-file CSV mirror on Kaggle (columns ``file`` and ``message``)

The corpus has no In-Reply-To / References headers, so threads have to be rebuilt
from normalised subjects, participants, dates and quoted text.

Identity: every copy of one message gets the same ``doc_id`` (a content hash). File paths are
for display only: CMU file names end with a dot ("1."), Windows drops that dot on extraction and
the Kaggle CSV keeps it, so a path is not a stable key across machines or sources.
"""

from __future__ import annotations

import csv
import email
import hashlib
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from email.message import Message
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

SENT_FOLDERS = frozenset({"_sent_mail", "sent", "sent_items"})

_REPLY_PREFIX = re.compile(r"^\s*(?:(?:re|fw|fwd)\s*(?:\[\d+\])?\s*:\s*)+", re.IGNORECASE)
_IS_REPLY = re.compile(r"^\s*re\s*(?:\[\d+\])?\s*:", re.IGNORECASE)
_QUOTE_MARKERS = ("-----original message-----", "----- forwarded by", "-----forwarded by")
_WS = re.compile(r"\s+")


def normalize_subject(subject: str) -> str:
    """Lower-case subject with any chain of RE:/FW:/FWD: prefixes removed."""
    return _WS.sub(" ", _REPLY_PREFIX.sub("", subject or "")).strip().lower()


def normalize_path(path: str) -> str:
    """Forward slashes, no outer slashes, no trailing dot on the file name: "allen-p/_sent_mail/1"."""
    parts = path.replace("\\", "/").strip("/").split("/")
    parts[-1] = parts[-1].rstrip(".") or parts[-1]
    return "/".join(parts)


@dataclass(frozen=True)
class EnronMessage:
    path: str  # normalised, e.g. "allen-p/_sent_mail/1" (display only; use doc_id as the key)
    user: str  # mailbox owner, e.g. "allen-p"
    folder: str  # top-level folder inside the mailbox, e.g. "_sent_mail"
    message_id: str
    date: datetime | None
    sender: str
    to: tuple[str, ...]
    cc: tuple[str, ...]
    subject: str
    body: str

    @property
    def is_sent(self) -> bool:
        return self.folder.lower() in SENT_FOLDERS

    @property
    def is_reply(self) -> bool:
        return bool(_IS_REPLY.match(self.subject))

    @property
    def has_quoted_text(self) -> bool:
        low = self.body.lower()
        return any(marker in low for marker in _QUOTE_MARKERS)

    def content_key(self) -> bytes:
        """Same key for every copy of one message (other folders, other mailboxes)."""
        date = self.date.isoformat() if self.date else ""
        parts = (self.sender, date, self.subject.lower(), _WS.sub(" ", self.body).strip())
        return hashlib.blake2b("\x1f".join(parts).encode("utf-8", "replace"), digest_size=16).digest()

    @property
    def doc_id(self) -> str:
        """Stable key for labels, splits, indexes and the test set (32 hex chars)."""
        return self.content_key().hex()


def _header(msg: Message, name: str) -> str:
    value = msg.get(name)
    return " ".join(str(value).split()) if value is not None else ""


def _getaddresses(value: str) -> list[tuple[str, str]]:
    """Lenient address parsing, the same on every Python version.

    Security releases (3.11.10+, 3.12.6+, 3.13) made `getaddresses` strict by default: one malformed
    address, e.g. `<"judy.judyhowe"@hotmail.com@enron.com>`, empties the whole header. Older releases
    kept the valid addresses, and the frozen split was built that way, so ask for lenient parsing.
    """
    try:
        return getaddresses([value], strict=False)
    except TypeError:  # releases before the `strict` argument are lenient already
        return getaddresses([value])


def _addresses(value: str) -> tuple[str, ...]:
    return tuple(addr.lower() for _, addr in _getaddresses(value) if addr) if value else ()


def _parse_date(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return None


def _body(msg: Message) -> str:
    if msg.is_multipart():
        texts = [
            part.get_payload()
            for part in msg.walk()
            if not part.is_multipart() and part.get_content_maintype() == "text"
        ]
        return "\n".join(t for t in texts if isinstance(t, str))
    payload = msg.get_payload()
    return payload if isinstance(payload, str) else ""


def parse_message(raw: str, path: str) -> EnronMessage:
    msg = email.message_from_string(raw)
    path = normalize_path(path)
    parts = path.split("/")
    sender = _addresses(_header(msg, "From"))
    return EnronMessage(
        path=path,
        user=parts[0],
        folder=parts[1] if len(parts) > 2 else "",
        message_id=_header(msg, "Message-ID"),
        date=_parse_date(_header(msg, "Date")),
        sender=sender[0] if sender else "",
        to=_addresses(_header(msg, "To")),
        cc=_addresses(_header(msg, "Cc")),
        subject=_header(msg, "Subject"),
        body=_body(msg),
    )


def iter_maildir(root: str | Path, limit: int | None = None) -> Iterator[EnronMessage]:
    """Yield messages from ``root`` (the ``maildir`` folder or its parent), in sorted path order."""
    base = Path(root)
    if (base / "maildir").is_dir():
        base = base / "maildir"
    if not base.is_dir():
        raise FileNotFoundError(f"maildir not found: {base}")
    files = sorted(p for p in base.rglob("*") if p.is_file() and not p.name.startswith("."))
    for i, p in enumerate(files):
        if limit is not None and i >= limit:
            break
        raw = p.read_bytes().decode("utf-8", errors="replace")
        yield parse_message(raw, p.relative_to(base).as_posix())


def iter_csv(path: str | Path, limit: int | None = None) -> Iterator[EnronMessage]:
    """Yield messages from the Kaggle ``emails.csv`` mirror."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if limit is not None and i >= limit:
                break
            yield parse_message(row["message"], row["file"])
