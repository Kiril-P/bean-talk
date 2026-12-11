#!/bin/sh
# Renders the deck to ../bean-talk-recorded.pdf with headless Chrome (needs internet for the Inter font).
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
TMP="$(mktemp -d)"
python3 build_html.py . "$TMP/deck.html"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --virtual-time-budget=5000 \
  --print-to-pdf=../bean-talk-recorded.pdf "file://$TMP/deck.html"
rm -rf "$TMP"
