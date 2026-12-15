"""Download QMSum and MeetingBank at pinned versions (issue #12; QMSum is also L3's source, #11).

    python -m orgmemory.ingest.download_meetings

Writes ``data/raw/qmsum/{train,val,test}.jsonl`` (QMSum's ALL domain, official splits) and
``data/raw/meetingbank/{train,validation,test}.json``, plus ``data/raw/meetings_manifest.json`` with
each file's size and sha256. Both sources are pinned to one revision, so a rebuild reads the same
bytes. Licences (DATA.md "Sources"): QMSum MIT, MeetingBank CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

QMSUM_COMMIT = "83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e"
QMSUM_URL = "https://raw.githubusercontent.com/Yale-LILY/QMSum/{commit}/data/ALL/jsonl/{split}.jsonl"
QMSUM_SPLITS = ("train", "val", "test")
MEETINGBANK_REPO = "huuuyeah/meetingbank"
MEETINGBANK_REVISION = "5b4fb6f67f490be93e249d70b732780932d19fe3"
MEETINGBANK_SPLITS = ("train", "validation", "test")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_qmsum(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in QMSUM_SPLITS:
        path = out_dir / f"{split}.jsonl"
        if not path.exists():
            url = QMSUM_URL.format(commit=QMSUM_COMMIT, split=split)
            with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:  # noqa: S310 (fixed https URL)
                shutil.copyfileobj(r, f)
        paths.append(path)
    return paths


def download_meetingbank(out_dir: Path) -> list[Path]:
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in MEETINGBANK_SPLITS:
        path = out_dir / f"{split}.json"
        if not path.exists():
            cached = hf_hub_download(
                MEETINGBANK_REPO, f"{split}.json", repo_type="dataset", revision=MEETINGBANK_REVISION
            )
            shutil.copyfile(cached, path)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qmsum-dir", default="data/raw/qmsum")
    ap.add_argument("--meetingbank-dir", default="data/raw/meetingbank")
    ap.add_argument("--manifest", default="data/raw/meetings_manifest.json")
    args = ap.parse_args(argv)

    files = download_qmsum(Path(args.qmsum_dir)) + download_meetingbank(Path(args.meetingbank_dir))
    manifest = {
        "qmsum_commit": QMSUM_COMMIT,
        "meetingbank_revision": MEETINGBANK_REVISION,
        "files": {p.as_posix(): {"bytes": p.stat().st_size, "sha256": _sha256(p)} for p in files},
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
