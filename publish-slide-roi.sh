#!/usr/bin/env bash
# Publish a unified sibling of an existing private NAS lecture.
# No media download, ASR, or overwrite of the original remote lecture.
set -Eeuo pipefail

cd -- "$(dirname -- "$(realpath -- "$0")")"
REPO="$PWD"
DATE="${1:-}"
fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
[[ $# == 1 && "$DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] ||
    fail "Usage: $0 YYYY-MM-DD"
[[ "$(date -d "$DATE" +%F)" == "$DATE" ]] || fail "Invalid recording date"

ENV_FILE="${LECTURE_ENV_FILE:-$REPO/.env}"
[[ -f "$ENV_FILE" && -r "$ENV_FILE" ]] || fail "Missing trusted local configuration"
# shellcheck source=/dev/null
source "$ENV_FILE"
: "${BASE:?Set BASE in the configuration file}"
: "${AUTH:?Set AUTH in the configuration file}"
: "${SMB_SHARE:?Set SMB_SHARE in the configuration file}"
: "${SMB_OUTPUT:?Set SMB_OUTPUT in the configuration file}"
WORK="${WORK:-$BASE/work}"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
SCRATCH_DIR="${SCRATCH_DIR:-/dev/shm}"
AUTH="$(realpath -m -- "$AUTH")"
OUT="$WORK/$DATE"
REMOTE="$SMB_OUTPUT\\$DATE"
TARGET="$DATE-unified"
[[ -d "$OUT" && -f "$OUT/source.txt" && ( -f "$OUT/slide_roi/roi_report.json" || -f "$OUT/roi_report.json" ) ]] ||
    fail "Missing existing lecture or ROI: $OUT"
[[ -r "$AUTH" && -x "$PYTHON" ]] || fail "Missing SMB auth file or Python interpreter"
command -v smbclient >/dev/null || fail "smbclient is required"
[[ -d "$SCRATCH_DIR" && -w "$SCRATCH_DIR" ]] || fail "Scratch directory is not writable"
exec 9>"$OUT/.lock"
flock -n 9 || fail "Output directory is locked"

# A previous successful publication (including human review edits) is immutable.
if smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "cd \"$TARGET\"" >/dev/null 2>&1; then
    echo "[SKIP] Existing unified NAS package: $SMB_OUTPUT\\$TARGET"
    exit 0
fi

"$PYTHON" scripts/lecture_export.py review "$OUT" --roi-mode zoom
TMP="$(mktemp -d "$SCRATCH_DIR/l2n-roi-$DATE-XXXXXX")"
trap 'rm -rf -- "$TMP"' EXIT

# For a finalized WORK lecture the NAS is only a review copy. Preserve any
# earlier NAS decisions in the old directory; the new sibling uses WORK's
# exact canonical filenames and review table. For a legacy split WORK job
# retain the compatibility behavior of merging the original NAS reviews.
review_args=()
if [[ -f "$OUT/roi_report.json" ]]; then
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" \
        -c "get \"source.txt\" \"$TMP/source.txt\""
    cmp -s -- "$OUT/source.txt" "$TMP/source.txt" || fail "NAS source differs: $REMOTE"
    echo "[INFO] Existing NAS review remains unchanged; publishing the WORK review to $TARGET"
else
    # Ensure the existing remote lecture refers to the same full-frame source.
    # Old crop-only packages have a different timeline/OCR; refuse to mix them.
    for rel in source.txt slides/timestamps.json slides_raw.json; do
        name="${rel##*/}"
        smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" \
            -c "get \"${rel//\//\\}\" \"$TMP/$name\""
        cmp -s -- "$OUT/$rel" "$TMP/$name" ||
            fail "NAS source differs or is missing: $REMOTE\\$rel"
    done

    # Read remote decisions, which may be newer than the locally generated table.
    review_args=()
    if smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" -c "get \"slides\review.tsv\" \"$TMP/original-review.tsv\""; then
        review_args+=(--original-review "$TMP/original-review.tsv")
    else
        fail "Cannot retrieve the original review. Copy the existing NAS package locally and migrate it with lecture_export.py unify."
    fi
    if smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" -c 'cd "slide_roi"' >/dev/null 2>&1; then
        smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" -c "get \"slide_roi\roi_report.json\" \"$TMP/remote-report.json\""
        cmp -s -- "$OUT/slide_roi/roi_report.json" "$TMP/remote-report.json" ||
            fail "Remote ROI differs from WORK; migrate the existing NAS package with lecture_export.py unify."
        smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" -c "get \"slide_roi\slides\review.tsv\" \"$TMP/crop-review.tsv\""
        review_args+=(--crop-review "$TMP/crop-review.tsv")
    fi
fi

ARCHIVE="$TMP/roi.tar"
touch "$ARCHIVE"
"$PYTHON" scripts/lecture_export.py archive "$OUT" --archive "$ARCHIVE" --include-source "${review_args[@]}"
REMOTE_STAGE="l2n-roi-upload-${TMP##*-}"
echo "[INFO] Uploading review directory to temporary NAS location: $SMB_OUTPUT\\$REMOTE_STAGE"
smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "mkdir \"$REMOTE_STAGE\""
smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$REMOTE_STAGE" -Tx "$ARCHIVE"
members="$(tar -tf "$ARCHIVE")"
while IFS= read -r file; do
    [[ "$file" =~ ^slides/(frame_[0-9]+(-uncrop)?\.jpg|timestamps\.json|review\.tsv)$ ]] || continue
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$REMOTE_STAGE\\slides" \
        -c "setmode \"${file##*/}\" -s"
done <<< "$members"
# No overwrite flag. An interrupted or concurrent upload cannot overwrite
# any previous ROI publication. Failed remote temporary directories remain.
smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "rename \"$REMOTE_STAGE\" \"$TARGET\""
echo "[SUCCESS] $SMB_OUTPUT\\$TARGET"
