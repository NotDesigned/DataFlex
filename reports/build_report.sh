#!/usr/bin/env bash
# Compile a frozen source copy, then render every output page for visual review.
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SOURCE="${1:-$SCRIPT_DIR/report.tex}"
DESTINATION="${2:-$PROJECT_ROOT/output/pdf}"
TECTONIC_BIN="${TECTONIC_BIN:-${HOME}/.local/bin/tectonic}"
if [[ ! -x "$TECTONIC_BIN" ]]; then
  TECTONIC_BIN="$(command -v tectonic || true)"
fi
[[ -x "$TECTONIC_BIN" ]] || { echo 'tectonic is required' >&2; exit 1; }
command -v pdftoppm >/dev/null || { echo 'Poppler pdftoppm is required' >&2; exit 1; }
command -v pdftotext >/dev/null || { echo 'Poppler pdftotext is required' >&2; exit 1; }
mkdir -p "$DESTINATION" "$PROJECT_ROOT/tmp/pdfs"
BUILD_DIR="$(mktemp -d "$PROJECT_ROOT/tmp/pdfs/build.XXXXXX")"
cp "$SOURCE" "$BUILD_DIR/report.tex"
if [[ -d "$(dirname "$SOURCE")/figures" ]]; then
  cp -R "$(dirname "$SOURCE")/figures" "$BUILD_DIR/figures"
fi
sha256sum "$BUILD_DIR/report.tex" > "$BUILD_DIR/source.sha256"
"$TECTONIC_BIN" --untrusted --keep-logs --keep-intermediates --outdir "$BUILD_DIR" "$BUILD_DIR/report.tex"
cp "$BUILD_DIR/report.pdf" "$DESTINATION/report.pdf"
cp "$BUILD_DIR/report.log" "$DESTINATION/report.log"
cp "$BUILD_DIR/source.sha256" "$DESTINATION/source.sha256"
pdfinfo "$DESTINATION/report.pdf" > "$DESTINATION/report.info.txt"
pdftotext -layout "$DESTINATION/report.pdf" "$DESTINATION/report.txt"
mkdir -p "$DESTINATION/preview"
# A shorter rebuild must not leave previews from removed pages behind.
shopt -s nullglob
PREVIOUS_PREVIEWS=("$DESTINATION"/preview/page-[0-9]*.png)
if ((${#PREVIOUS_PREVIEWS[@]})); then
  rm -- "${PREVIOUS_PREVIEWS[@]}"
fi
pdftoppm -scale-to 1600 -png "$DESTINATION/report.pdf" "$DESTINATION/preview/page" >/dev/null 2>&1
printf 'Built %s\nPreview pages in %s\nSource copy retained in %s\n' "$DESTINATION/report.pdf" "$DESTINATION/preview" "$BUILD_DIR"
