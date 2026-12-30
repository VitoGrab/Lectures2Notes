#!/usr/bin/env bash
# OCR selected exercise photos already stored beside a processed recording on the NAS.
set -Eeuo pipefail

cd -- "$(dirname -- "$(realpath -- "$0")")"
REPO="$PWD"
usage() { echo "Usage: ${0##*/} LECTURE_DIR [HH:MM[:SS]]"; }
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
if (( $# < 1 || $# > 2 )); then usage >&2; exit 2; fi

ENV_FILE="${LECTURE_ENV_FILE:-$REPO/.env}"
[[ -r "$ENV_FILE" ]] || { echo "[ERROR] Missing trusted local configuration" >&2; exit 1; }
# shellcheck source=/dev/null
source "$ENV_FILE"
: "${BASE:?Set BASE in configuration}"
: "${AUTH:?Set AUTH in configuration}"
: "${SMB_SHARE:?Set SMB_SHARE in configuration}"
: "${SMB_OUTPUT:?Set SMB_OUTPUT in configuration}"

# Keep the existing CPU OCR and SMB configuration. No input media download,
# ASR, slide extraction or review stage is involved.
exec "${PYTHON:-$REPO/.venv/bin/python}" scripts/process_photos.py "$@" \
    --work "${WORK:-$BASE/work}" --auth "$(realpath -m -- "$AUTH")" \
    --share "$SMB_SHARE" --remote-root "$SMB_OUTPUT" \
    --languages "${OCR_LANGUAGES:-pol+eng}" --psm "${OCR_PSM:-11}" \
    --ocr-threads "${OCR_THREADS:-4}" --timezone "${PHOTO_TIMEZONE:-Europe/Warsaw}"
