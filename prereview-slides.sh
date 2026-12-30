#!/usr/bin/env bash
# Generate independent duplicate proposals for existing WORK lectures.
# Only the alternate review TSV is published; never modify a human review on either side.
set -Eeuo pipefail

SCRIPT="$(realpath -- "$0")"
cd -- "$(dirname -- "$SCRIPT")"
fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
ENV_FILE="${LECTURE_ENV_FILE:-$PWD/.env}"
[[ -r "$ENV_FILE" ]] || fail "Missing trusted local configuration"
source "$ENV_FILE"
: "${BASE:?Set BASE in configuration}"
: "${AUTH:?Set AUTH in configuration}"
: "${SMB_SHARE:?Set SMB_SHARE in configuration}"
: "${SMB_OUTPUT:?Set SMB_OUTPUT in configuration}"
WORK="${WORK:-$BASE/work}"
PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
SCRATCH_DIR="${SCRATCH_DIR:-/dev/shm}"
AUTH="$(realpath -m -- "$AUTH")"
[[ -r "$AUTH" && -x "$PYTHON" ]] || fail "Missing SMB auth file or Python interpreter"
command -v smbclient >/dev/null || fail "smbclient is required"

valid_job_id() {
    local id="$1" date_part
    # The ID is also interpolated into SMB command strings.
    [[ "$id" != */* && "$id" != *\\* && "$id" != *\"* &&
       "$id" != *';'* && "$id" != *'*'* && "$id" != *'?'* &&
       ! "$id" =~ [[:cntrl:]] ]] || return 1
    if [[ "$id" =~ ^([0-9]{4}-[0-9]{2}-[0-9]{2})(\ [0-9]{2,})?$ ]]; then
        date_part="${BASH_REMATCH[1]}"
        [[ "$(date -d "$date_part" +%F 2>/dev/null)" == "$date_part" ]]
    else
        [[ "$id" =~ ^unknown\ [0-9]{2,}\ -\ .*$ ]]
    fi
}

if [[ "${1:-}" == --one ]]; then
    [[ $# == 4 ]] || fail "Invalid internal invocation"
    DATE="$2"
    suffix="$3"
    name="$4"
    [[ "$name" =~ ^review\.auto(-[A-Za-z0-9_-]+)?\.tsv$ ]] || fail "Invalid alternate review filename"
    valid_job_id "$DATE" && [[ -z "$suffix" || "$suffix" == -unified ]] || fail "Invalid lecture ID or suffix"
    OUT="$WORK/$DATE"
    [[ -f "$OUT/transcript.json" && -f "$OUT/slides/timestamps.json" && -f "$OUT/source.txt" ]] || fail "Not a processed visual lecture: $OUT"
    exec 9>"$OUT/.lock"
    flock -n 9 || fail "Output directory is locked"
    if [[ -f "$OUT/roi_report.json" ]]; then
        mode=zoom
    elif [[ -e "$OUT/slide_roi" || -e "$OUT/.roi-finalize" ]]; then
        fail "Finalize the legacy ROI layout before pre-review: $OUT"
    else
        mode=off
    fi
    "$PYTHON" scripts/prereview_slides.py "$OUT" --roi-mode "$mode" --output-name "$name"
    TMP="$(mktemp -d "$SCRATCH_DIR/l2n-prereview-XXXXXX")"
    trap 'rm -rf -- "$TMP"' EXIT
    REMOTE="$SMB_OUTPUT\\$DATE$suffix"
    # Same source and visual metadata, including crop hashes when available.
    files=(source.txt slides/timestamps.json slides_raw.json)
    [[ "$mode" != zoom ]] || files+=(roi_report.json)
    for rel in "${files[@]}"; do
        directory="$REMOTE"
        [[ "$rel" != slides/* ]] || directory="$REMOTE\\slides"
        smbclient "$SMB_SHARE" -A "$AUTH" -D "$directory" -c "get \"${rel##*/}\" \"$TMP/check\""
        cmp -s "$OUT/$rel" "$TMP/check" || fail "NAS visual bundle differs: $rel"
    done
    REMOTE="$REMOTE\\slides"
    TSV="$OUT/slides/$name"
    if smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" \
        -c "get \"$name\" \"$TMP/existing.tsv\"" >/dev/null 2>&1; then
        cmp -s "$TSV" "$TMP/existing.tsv" || fail "NAS $name differs; choose a fresh alternate filename"
        echo "[SKIP] Existing identical automatic review: $DATE"
        exit 0
    fi
    staged="review.auto-${TMP##*-}.tmp"
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" -c "put \"$TSV\" \"$staged\""
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" -c "setmode \"$staged\" -s"
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$REMOTE" -c "rename \"$staged\" \"$name\""
    echo "[OK] $DATE: $name published; review.tsv unchanged"
    exit 0
fi

suffix=""
all=0
name=review.auto.tsv
dates=()
while (( $# )); do
    case "$1" in
        --all) all=1 ;;
        --nas-unified) suffix=-unified ;;
        --output-name)
            [[ $# -ge 2 ]] || fail "Missing alternate review filename"
            name="$2"
            shift ;;
        -h|--help) echo "Usage: $0 [--nas-unified] [--output-name review.auto-NAME.tsv] LECTURE_ID [LECTURE_ID ...] | --all"; exit 0 ;;
        *) dates+=("$1") ;;
    esac
    shift
done
[[ "$name" =~ ^review\.auto(-[A-Za-z0-9_-]+)?\.tsv$ ]] || fail "Invalid alternate review filename"
if (( all )); then
    [[ ${#dates[@]} == 0 ]] || fail "Use dates or --all"
    for dir in "$WORK"/*; do
        valid_job_id "${dir##*/}" || continue
        [[ -f "$dir/transcript.json" && -f "$dir/slides/timestamps.json" ]] || continue
        dates+=("${dir##*/}")
    done
fi
(( ${#dates[@]} )) || fail "No visual lectures selected"
ok=0
failed=0
for date in "${dates[@]}"; do
    if bash "$SCRIPT" --one "$date" "$suffix" "$name"; then
        ok=$((ok+1))
    else
        echo "[FAILED] $date" >&2
        failed=$((failed+1))
    fi
done
printf '[SUMMARY] %d succeeded, %d failed\n' "$ok" "$failed"
(( failed == 0 ))
