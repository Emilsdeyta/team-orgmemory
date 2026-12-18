"""Verify or fetch the deployment artifacts used by the offline demo (#24).

    python scripts/fetch_artifacts.py --dir artifacts/current
    python scripts/fetch_artifacts.py --dir artifacts/current --url <base-url-or-directory>
    python scripts/fetch_artifacts.py --dir artifacts/current --write-manifest

An artifact directory must hold manifest.json, models/m1.onnx, models/m2.onnx, models/m3.gguf and
SHA256SUMS. Every file listed in SHA256SUMS is checked before a download replaces the target
(D-product.md decision 8). Without --url, or with --offline/--verify-only, only the local directory
is verified and no network is used. ``--write-manifest`` hashes the local files in ``--dir`` and
writes full 64-character SHA-256 entries to both manifest.json and SHA256SUMS before verifying.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from urllib.parse import quote

REQUIRED_FILES = (
    "manifest.json",
    "models/m1.onnx",
    "models/m2.onnx",
    "models/m3.gguf",
)
REQUIRED_MODEL_FILES = (
    "models/m1.onnx",
    "models/m2.onnx",
    "models/m3.gguf",
)
CHECKSUM_FILE = "SHA256SUMS"
MANIFEST_FILE = "manifest.json"
DEFAULT_DIR = Path("artifacts/current")
CHUNK = 1024 * 1024


class ArtifactError(RuntimeError):
    """The artifact directory or its checksums are missing or invalid."""


def _safe_relative(name: str) -> str:
    cleaned = name.strip()
    if cleaned.startswith("*"):
        cleaned = cleaned[1:]
    cleaned = cleaned.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    parts = PurePosixPath(cleaned).parts
    if not parts or cleaned.startswith("/") or ".." in parts:
        raise ArtifactError(f"unsafe path in {CHECKSUM_FILE}: {name!r}")
    if len(parts[0]) >= 2 and parts[0][1] == ":":
        raise ArtifactError(f"unsafe path in {CHECKSUM_FILE}: {name!r}")
    return "/".join(parts)


def parse_sha256sums(path: str | Path) -> dict[str, str]:
    checksum_path = Path(path)
    if not checksum_path.is_file():
        raise ArtifactError(f"missing {CHECKSUM_FILE}: {checksum_path}")
    try:
        lines = checksum_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ArtifactError(f"cannot read {checksum_path}: {exc}") from exc
    checksums: dict[str, str] = {}
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ArtifactError(f"malformed {CHECKSUM_FILE} line {lineno}: {raw!r}")
        digest, name = parts
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ArtifactError(f"malformed digest in {CHECKSUM_FILE} line {lineno}") from exc
        checksums[_safe_relative(name)] = digest.lower()
    if not checksums:
        raise ArtifactError(f"{CHECKSUM_FILE} has no entries: {checksum_path}")
    return checksums


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifacts(directory: str | Path = DEFAULT_DIR) -> dict[str, str]:
    """Check the required layout and every SHA256SUMS entry; return path -> digest."""
    root = Path(directory)
    if not root.is_dir():
        raise ArtifactError(f"artifact directory not found: {root}")
    missing = [rel for rel in REQUIRED_FILES if not (root / rel).is_file()]
    if missing:
        raise ArtifactError(f"missing required artifact files in {root}: {', '.join(missing)}")
    checksums = parse_sha256sums(root / CHECKSUM_FILE)
    for rel in REQUIRED_FILES:
        if rel not in checksums:
            raise ArtifactError(f"{CHECKSUM_FILE} has no checksum for required file: {rel}")
    for rel, expected in checksums.items():
        path = root / rel
        if not path.is_file():
            raise ArtifactError(f"file listed in {CHECKSUM_FILE} is missing: {rel}")
        actual = sha256_file(path)
        if actual != expected:
            raise ArtifactError(f"checksum mismatch for {rel}: expected {expected}, got {actual}")
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"invalid manifest.json in {root}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ArtifactError(f"manifest.json in {root} must be a JSON object")
    return checksums


def _is_url(source: str) -> bool:
    return "://" in source


def write_manifest(directory: str | Path = DEFAULT_DIR) -> dict[str, str]:
    """Hash local artifact files and write full SHA-256 ``manifest.json`` + ``SHA256SUMS``."""
    root = Path(directory)
    if not root.is_dir():
        raise ArtifactError(f"artifact directory not found: {root}")
    missing = [rel for rel in REQUIRED_MODEL_FILES if not (root / rel).is_file()]
    if missing:
        raise ArtifactError(
            f"missing required artifact files in {root}: {', '.join(missing)}"
        )

    manifest_path = root / MANIFEST_FILE
    manifest: dict[str, object] = {}
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"invalid {MANIFEST_FILE} in {root}: {exc}") from exc
        if not isinstance(existing, dict):
            raise ArtifactError(f"{MANIFEST_FILE} in {root} must be a JSON object")
        manifest = dict(existing)

    files_meta: dict[str, dict[str, object]] = {}
    checksums: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in (CHECKSUM_FILE, MANIFEST_FILE):
            continue
        digest = sha256_file(path)
        checksums[relative] = digest
        files_meta[relative] = {"sha256": digest, "bytes": path.stat().st_size}

    manifest["algorithm"] = "sha256"
    manifest["files"] = files_meta
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    checksums[MANIFEST_FILE] = sha256_file(manifest_path)
    lines = [f"{checksums[rel]}  {rel}" for rel in sorted(checksums)]
    (root / CHECKSUM_FILE).write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    return verify_artifacts(root)


def _fetch_one(source: str, relative: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _is_url(source):
        url = source.rstrip("/") + "/" + "/".join(quote(part) for part in relative.split("/"))
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(destination, "wb") as out:
                shutil.copyfileobj(response, out, length=CHUNK)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ArtifactError(f"cannot download {url}: {exc}") from exc
        return
    source_file = Path(source) / relative
    if not source_file.is_file():
        raise ArtifactError(f"source artifact not found: {source_file}")
    try:
        shutil.copyfile(source_file, destination)
    except OSError as exc:
        raise ArtifactError(f"cannot copy {source_file}: {exc}") from exc


def fetch_artifacts(
    source: str, directory: str | Path = DEFAULT_DIR, *, force: bool = False
) -> dict[str, str]:
    """Fetch a checksum-verified artifact directory from a URL/local directory."""
    target = Path(directory)
    if not force:
        try:
            return verify_artifacts(target)
        except ArtifactError:
            pass
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".artifacts-", dir=target.parent) as tmp:
        staging = Path(tmp)
        _fetch_one(source, CHECKSUM_FILE, staging / CHECKSUM_FILE)
        checksums = parse_sha256sums(staging / CHECKSUM_FILE)
        for rel in REQUIRED_FILES:
            if rel not in checksums:
                raise ArtifactError(
                    f"{CHECKSUM_FILE} from {source} has no checksum for required file: {rel}"
                )
        for rel in checksums:
            if rel != CHECKSUM_FILE:
                _fetch_one(source, rel, staging / rel)
        verify_artifacts(staging)
        for file in staging.rglob("*"):
            if not file.is_file():
                continue
            destination = target / file.relative_to(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(file, destination)
    return verify_artifacts(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or fetch checksummed OrgMemory artifacts.")
    parser.add_argument(
        "--dir", default=str(DEFAULT_DIR), help="artifact directory (default: artifacts/current)"
    )
    parser.add_argument("--url", default=None, help="base URL or local directory to fetch from")
    parser.add_argument(
        "--force", action="store_true", help="download even when the local directory is already valid"
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="hash local files in --dir and write full 64-character manifest.json + SHA256SUMS",
    )
    parser.add_argument(
        "--offline",
        "--verify-only",
        action="store_true",
        dest="offline",
        help="verify local artifacts only; never use the network",
    )
    args = parser.parse_args(argv)
    directory = Path(args.dir)
    try:
        if args.write_manifest:
            if args.url and not args.offline:
                raise ArtifactError(
                    "--write-manifest operates on local --dir files; do not pass --url"
                )
            checksums = write_manifest(directory)
            print(
                f"OK: wrote {MANIFEST_FILE} and {CHECKSUM_FILE} in {directory} "
                f"({len(checksums)} files, {len(REQUIRED_FILES)} required)"
            )
            return 0
        if args.url and not args.offline:
            checksums = fetch_artifacts(args.url, directory, force=args.force)
        else:
            checksums = verify_artifacts(directory)
    except ArtifactError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if args.url is None or args.offline:
            print(
                "Hint: copy an offline bundle to --dir, run --write-manifest when raw files "
                "arrive, or pass --url <base-url-or-directory>.",
                file=sys.stderr,
            )
        return 1
    print(f"OK: {directory} verified ({len(checksums)} files, {len(REQUIRED_FILES)} required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
