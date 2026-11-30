#!/usr/bin/env bash
# Download and extract the CMU Enron corpus, May 7, 2015 version (about 1.7 GB compressed).
# Usage: bash scripts/download_enron.sh [destination]   (default: data/raw/enron)
set -euo pipefail

URL="https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
DEST="${1:-data/raw/enron}"
ARCHIVE="$DEST/enron_mail_20150507.tar.gz"

mkdir -p "$DEST"
if [ -d "$DEST/maildir" ]; then
  echo "Already extracted: $DEST/maildir"
  exit 0
fi

# -C - resumes a broken download
curl -L --fail -C - -o "$ARCHIVE" "$URL"

echo "SHA-256 (record it in DATA.md):"
if command -v sha256sum >/dev/null; then sha256sum "$ARCHIVE"; else shasum -a 256 "$ARCHIVE"; fi

tar -xzf "$ARCHIVE" -C "$DEST"
echo "Done: $DEST/maildir"
