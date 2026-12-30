#!/usr/bin/env bash
# Run resumable local lecture jobs sequentially and publish review bundles to a private NAS.
set -Eeuo pipefail

SCRIPT="$(realpath -- "$0")"

usage() {
    printf 'Usage: %s <filename> [<filename> ...]\n' "${0##*/}"
    printf '       %s --list <file> [-l <file> ...]\n' "${0##*/}"
    printf 'List files contain one literal source filename per line (UTF-8).\n'
}

run_batch() {
    local -a media_files=() lines=() results=()
    local list line media rc i total succeeded=0 failed=0 interrupted=0
    while (( $# )); do
        case "$1" in
            -h|--help) usage; return 0 ;;
            -l|--list)
                if [[ $# -lt 2 || ! -f "$2" || ! -r "$2" ]]; then
                    printf '[ERROR] A readable list file is required: %s\n' "${2:-<missing>}" >&2
                    return 2
                fi
                list="$2"
                # Read before changing directory or starting any jobs. Do not
                # split on spaces, expand globs, or interpret shell syntax.
                mapfile -t lines < "$list"
                if (( ${#lines[@]} )); then
                    lines[0]="${lines[0]#$'\xef\xbb\xbf'}"
                fi
                for line in "${lines[@]}"; do
                    line="${line%$'\r'}"
                    [[ "$line" =~ ^[[:space:]]*$ ]] || media_files+=("$line")
                done
                shift 2 ;;
            --)
                shift
                media_files+=("$@")
                break ;;
            -*)
                printf '[ERROR] Unknown option: %s\n' "$1" >&2
                usage >&2
                return 2 ;;
            *) media_files+=("$1"); shift ;;
        esac
    done
    total=${#media_files[@]}
    if (( total == 0 )); then
        usage >&2
        return 2
    fi

    for ((i=0; i<total; i++)); do
        media="${media_files[i]}"
        printf '\n[BATCH %d/%d] %s\n' "$((i+1))" "$total" "$media"
        # A fresh Bash process is essential: invoking the existing job as a
        # conditional shell function would suppress errexit inside the job.
        if bash "$SCRIPT" --single-job "$media"; then
            rc=0
            succeeded=$((succeeded+1))
        else
            rc=$?
            failed=$((failed+1))
            printf '[BATCH FAILED] %s (exit %d)\n' "$media" "$rc" >&2
        fi
        results+=("$rc")
        # Respect an interrupted/terminated job instead of starting another.
        if (( rc == 130 || rc == 143 )); then
            interrupted="$rc"
            break
        fi
    done

    printf '\n[BATCH SUMMARY] %d succeeded, %d failed, %d not run (%d total)\n' \
        "$succeeded" "$failed" "$((total-${#results[@]}))" "$total"
    for ((i=0; i<total; i++)); do
        if (( i >= ${#results[@]} )); then
            printf '  NOT RUN  %s\n' "${media_files[i]}"
        elif (( results[i] == 0 )); then
            printf '  OK       %s\n' "${media_files[i]}"
        else
            printf '  FAILED   %s (exit %d)\n' "${media_files[i]}" "${results[i]}"
        fi
    done
    if (( interrupted )); then
        return "$interrupted"
    elif (( total == 1 )); then
        return "${results[0]}"
    elif (( failed )); then
        return 1
    fi
    return 0
}

# Internal child entry point, not part of the batch-facing interface.
if [[ "${1:-}" != --single-job ]]; then
    run_batch "$@"
    exit 0
fi
shift
[[ $# == 1 && -n "$1" ]] || { usage >&2; exit 2; }

cd -- "$(dirname -- "$SCRIPT")"
REPO="$PWD"
MEDIA="$1"
STAGE="Initialization"
STATUS=""

fail() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

on_error() {
    local rc=$?
    if [[ -n "$STATUS" && -d "$STATUS" ]]; then
        printf '%s | %s | Exit: %s\n' "$(date -Iseconds)" "$STAGE" "$rc" > "$STATUS/error"
    fi
    printf '\n[ERROR] %s | Stage: %s | Exit: %s\n' "$MEDIA" "$STAGE" "$rc" >&2
    exit "$rc"
}
trap on_error ERR

# This is a trusted local Bash configuration file, never a downloaded file.
ENV_FILE="${LECTURE_ENV_FILE:-$REPO/.env}"
[[ -f "$ENV_FILE" && -r "$ENV_FILE" ]] || fail "Copy .env.example to .env (or set LECTURE_ENV_FILE)"
# shellcheck source=/dev/null
source "$ENV_FILE"
: "${BASE:?Set BASE in the configuration file}"
: "${AUTH:?Set AUTH in the configuration file}"
: "${SMB_SHARE:?Set SMB_SHARE in the configuration file}"
: "${SMB_DIR:?Set SMB_DIR in the configuration file}"
: "${SMB_OUTPUT:?Set SMB_OUTPUT in the configuration file}"
AUTH="$(realpath -m -- "$AUTH")"
INPUT="${INPUT:-$BASE/input}"
WORK="${WORK:-$BASE/work}"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
SCRATCH_DIR="${SCRATCH_DIR:-/dev/shm}"
ROI_MODE="${ROI_MODE:-zoom}"
SLIDE_INTERVAL="${SLIDE_INTERVAL:-1}"
SLIDE_ROI="${SLIDE_ROI:-0.25 0.27 0.75 0.935}"
OCR_LANGUAGES="${OCR_LANGUAGES:-pol+eng}"
OCR_PSM="${OCR_PSM:-11}"
OCR_THREADS="${OCR_THREADS:-4}"

[[ "$ROI_MODE" == zoom || "$ROI_MODE" == off ]] || fail "ROI_MODE must be zoom or off"
read -r -a ROI_ARGS <<< "$SLIDE_ROI"
[[ ${#ROI_ARGS[@]} == 4 ]] || fail "SLIDE_ROI must contain four numbers"

# SMB command strings are not shell commands. Reject command delimiters too.
[[ "$MEDIA" != */* && "$MEDIA" != *\\* && "$MEDIA" != *\"* &&
   "$MEDIA" != *';'* && "$MEDIA" != *'*'* && "$MEDIA" != *'?'* &&
   ! "$MEDIA" =~ [[:cntrl:]] ]] || fail "Invalid source filename"

case "${MEDIA,,}" in
    *.mkv|*.mp4|*.avi|*.mov|*.webm) TYPE=video ;;
    *.m4a|*.mp3|*.wav|*.aac|*.ogg|*.flac) TYPE=audio ;;
    *) fail "Unsupported media format" ;;
esac
LOCAL="$INPUT/$MEDIA"

DATE=""
if [[ "$MEDIA" =~ ([0-9]{4})-([0-9]{2})-([0-9]{2}) ]]; then
    DATE="${BASH_REMATCH[1]}-${BASH_REMATCH[2]}-${BASH_REMATCH[3]}"
elif [[ "$MEDIA" =~ ([0-9]{2})\.([0-9]{2})\.([0-9]{4}) ]]; then
    DATE="${BASH_REMATCH[3]}-${BASH_REMATCH[2]}-${BASH_REMATCH[1]}"
fi
if [[ -n "$DATE" && "$(date -d "$DATE" +%F 2>/dev/null)" != "$DATE" ]]; then
    DATE=""
fi

# Serialize name allocation across invocations sharing WORK. The per-job
# lock below continues to protect the selected recording during processing.
mkdir -p "$BASE" "$INPUT" "$WORK"
exec 8>"$WORK/.allocation.lock"
flock 8
JOB_ID=""
local_names=()
for dir in "$WORK"/*; do
    [[ -e "$dir" || -L "$dir" ]] || continue
    name="${dir##*/}"
    local_names+=("$name")
    [[ -d "$dir" && ! -L "$dir" && -f "$dir/source.txt" && ! -L "$dir/source.txt" ]] || continue
    if [[ -n "$DATE" ]]; then
        [[ "$name" == "$DATE" || "$name" =~ ^$DATE\ [0-9]{2,}$ ]] || continue
    else
        [[ "$name" =~ ^unknown\ [0-9]{2,}\ -\ (.*)$ && "${BASH_REMATCH[1]}" == "${MEDIA%.*}" ]] || continue
    fi
    # Look for the source before choosing any new name, even if a lower
    # numbered slot has since been deleted.
    if [[ "$(cat "$dir/source.txt")" == "$MEDIA" ]]; then
        [[ -z "$JOB_ID" ]] || fail "Multiple existing jobs for source: $MEDIA"
        JOB_ID="$name"
    fi
done

if [[ -z "$JOB_ID" ]]; then
    # Also reserve names which exist only on the NAS. A failed listing is
    # not evidence that the remote destination is empty.
    [[ -r "$AUTH" ]] || fail "SMB authentication file is not readable"
    command -v smbclient >/dev/null || fail "smbclient is required"
    listing=$(LC_ALL=C smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c 'ls') ||
        fail "Cannot list NAS output directory"
    remote_names=()
    while IFS= read -r line; do
        # smbclient ls: filename, DOS attributes, size, modification time.
        if [[ "$line" =~ ^[[:space:]]+(.+[^[:space:]])[[:space:]]+[A-Z]+[[:space:]]+[0-9]+[[:space:]] ]]; then
            remote_names+=("${BASH_REMATCH[1]}")
        fi
    done <<< "$listing"
    index=1
    while :; do
        if [[ -n "$DATE" ]]; then
            if (( index == 1 )); then
                candidate="$DATE"
            else
                printf -v candidate '%s %02d' "$DATE" "$index"
            fi
            prefix="$candidate"
        else
            printf -v prefix 'unknown %02d - ' "$index"
            candidate="$prefix${MEDIA%.*}"
        fi
        occupied=false
        for name in "${local_names[@]}" "${remote_names[@]}"; do
            if [[ -n "$DATE" && "${name,,}" == "$prefix" ]] ||
               [[ -z "$DATE" && "${name,,}" == "$prefix"* ]]; then
                occupied=true
                break
            fi
        done
        if [[ "$occupied" == false ]]; then
            JOB_ID="$candidate"
            break
        fi
        index=$((index+1))
    done
fi

OUT="$WORK/$JOB_ID"
STATUS="$OUT/status"
mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || fail "Output directory is locked"

if [[ -f "$OUT/source.txt" ]]; then
    [[ "$(cat "$OUT/source.txt")" == "$MEDIA" ]] || fail "Output belongs to another recording: $OUT"
elif [[ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 ! -name .lock -print -quit)" ]]; then
    fail "Existing output without source identifier"
fi
mkdir -p "$STATUS"
printf '%s\n' "$MEDIA" > "$OUT/source.txt"
flock -u 8
exec 8>&-

echo "[START] $MEDIA"
echo "[TYPE]  $TYPE"
echo "[OUT]   $OUT"

if [[ -f "$STATUS/completed.done" ]]; then
    echo "[SKIP] Recording already completed"
    exit 0
fi

# Bind a partial job to its visual settings and source/destination locations.
# The auth file's contents are never stored. Old partial jobs get a profile
# on first invocation; their existing stage markers are still honored.
profile="$(printf '%q\n' "$SMB_SHARE" "$SMB_DIR" "$SMB_OUTPUT" "$INPUT" "$ROI_MODE" \
                  "$SLIDE_INTERVAL" "$SLIDE_ROI" "$OCR_LANGUAGES" "$OCR_PSM" "$OCR_THREADS")"
if [[ -f "$STATUS/process-profile" ]]; then
    [[ "$(cat "$STATUS/process-profile")" == "$profile" ]] ||
        fail "Job configuration changed; use the original configuration or a separate WORK directory"
else
    printf '%s\n' "$profile" > "$STATUS/process-profile.tmp"
    mv -- "$STATUS/process-profile.tmp" "$STATUS/process-profile"
fi
rm -f -- "$STATUS/error"

run_stage() {
    local name="$1"
    shift
    STAGE="$name"
    if [[ -f "$STATUS/$name.done" ]]; then
        printf '[SKIP] %s\n' "$name"
        return 0
    fi
    printf '\n[RUNNING] %s\n' "$name"
    date -Iseconds > "$STATUS/$name.running"
    "$@"
    date -Iseconds > "$STATUS/$name.done.tmp"
    mv -- "$STATUS/$name.done.tmp" "$STATUS/$name.done"
    rm -f -- "$STATUS/$name.running"
    printf '[OK] %s\n' "$name"
}

download_media() {
    if [[ -s "$LOCAL" ]]; then
        echo "[INFO] Reusing local source"
        return 0
    fi
    rm -f -- "$LOCAL.part"
    (
        cd "$INPUT"
        smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_DIR" \
            -c "get \"$MEDIA\" \"$MEDIA.part\""
    )
    test -s "$LOCAL.part"
    mv -- "$LOCAL.part" "$LOCAL"
}

run_roi() {
    # The crop stage publishes atomically. A crash after publication but before
    # the shell marker is recoverable only when every required hash matches.
    if [[ -d "$OUT/.roi-finalize" ]]; then
        "$PYTHON" scripts/lecture_export.py finalize "$OUT"
    elif [[ ! -e "$OUT/roi_report.json" && ! -e "$OUT/slide_roi" && ! -L "$OUT/slide_roi" ]]; then
        "$PYTHON" scripts/crop_zoom_slides.py "$OUT" \
            --languages "$OCR_LANGUAGES" --psm "$OCR_PSM" --ocr-threads "$OCR_THREADS"
    fi
    "$PYTHON" scripts/lecture_export.py verify-roi "$OUT"
}

# The immutable manifest identifies the visual bundle. review.tsv is
# deliberately excluded: it belongs to the reviewer after publication.
publish_slides() (
    set -Eeuo pipefail
    local tmp archive remote_stage file
    tmp=$(mktemp -d "$SCRATCH_DIR/l2n-slides-XXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    archive="$tmp/visual.tar"
    touch "$archive"
    "$PYTHON" scripts/lecture_export.py visual-manifest "$OUT" --roi-mode "$ROI_MODE" > "$tmp/local.json"
    if smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$JOB_ID" \
        -c "get \"slides-ready.json\" \"$tmp/remote.json\"" >/dev/null 2>&1; then
        cmp -s "$tmp/local.json" "$tmp/remote.json" || fail "NAS visual bundle differs"
        echo "[INFO] Slides already published; preserving remote review"
        exit 0
    fi
    "$PYTHON" scripts/lecture_export.py visual-archive "$OUT" --roi-mode "$ROI_MODE" --archive "$archive"
    remote_stage="l2n-slides-upload-${tmp##*-}"
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "mkdir \"$remote_stage\""
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$remote_stage" -Tx "$archive"
    local members
    members=$(tar -tf "$archive")
    while IFS= read -r file; do
        [[ "$file" =~ ^slides/(frame_[0-9]+(-uncrop)?\.jpg|timestamps\.json|review\.tsv)$ ]] || continue
        smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$remote_stage\\slides" \
            -c "setmode \"${file##*/}\" -s"
    done <<< "$members"
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "rename \"$remote_stage\" \"$JOB_ID\""
    echo "[INFO] Slides and review.tsv ready for human review on NAS"
)

export_asr_after_slides() (
    set -Eeuo pipefail
    local tmp archive remote_stage item rel
    tmp=$(mktemp -d "$SCRATCH_DIR/l2n-asr-XXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    "$PYTHON" scripts/lecture_export.py visual-manifest "$OUT" --roi-mode "$ROI_MODE" > "$tmp/local.json"
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$JOB_ID" \
        -c "get \"slides-ready.json\" \"$tmp/remote.json\""
    cmp -s "$tmp/local.json" "$tmp/remote.json" || fail "NAS visual bundle differs"
    archive="$tmp/asr.tar"
    touch "$archive"
    "$PYTHON" scripts/lecture_export.py asr-archive "$OUT" --archive "$archive"
    remote_stage="l2n-asr-upload-${tmp##*-}"
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "mkdir \"$remote_stage\""
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$remote_stage" -Tx "$archive"
    # Publish ASR-only artifacts without overwriting existing files. A retry
    # accepts identical artifacts; an incompatible existing file fails closed.
    local -a existing=()
    for item in transcript.json transcript.txt asr_suspects.json asr_audit; do
        if [[ "$item" == asr_audit ]]; then
            if smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$JOB_ID" -c 'cd "asr_audit"' >/dev/null 2>&1; then
                local members
                members=$(tar -tf "$archive")
                while IFS= read -r rel; do
                    [[ "$rel" == asr_audit/* ]] || continue
                    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$JOB_ID\\asr_audit" \
                        -c "get \"${rel##*/}\" \"$tmp/check\""
                    cmp -s "$OUT/$rel" "$tmp/check" || fail "Existing NAS ASR artifact differs: $rel"
                done <<< "$members"
                existing+=("$item")
                continue
            fi
        elif smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$JOB_ID" \
            -c "get \"$item\" \"$tmp/check\"" >/dev/null 2>&1; then
            cmp -s "$OUT/$item" "$tmp/check" || fail "Existing NAS ASR artifact differs: $item"
            existing+=("$item")
            continue
        fi
        smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" \
            -c "rename \"$remote_stage\\$item\" \"$JOB_ID\\$item\""
    done
    # Remove only our own redundant staged files from an interrupted retry.
    for item in "${existing[@]}"; do
        if [[ "$item" == asr_audit ]]; then
            local members
            members=$(tar -tf "$archive")
            while IFS= read -r rel; do
                [[ "$rel" == asr_audit/* ]] || continue
                smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$remote_stage\\asr_audit" \
                    -c "del \"${rel##*/}\""
            done <<< "$members"
            smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$remote_stage" -c 'rmdir "asr_audit"'
        else
            smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$remote_stage" -c "del \"$item\""
        fi
    done
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "rmdir \"$remote_stage\""
    echo "[INFO] ASR export finished; NAS slides and review unchanged"
)

export_to_nas() (
    set -Eeuo pipefail
    ARCHIVE=$(mktemp "$SCRATCH_DIR/.export-XXXXXX.tar")
    trap 'rm -f -- "$ARCHIVE"' EXIT
    REMOTE_STAGE="l2n-upload-${ARCHIVE##*.export-}"
    REMOTE_STAGE="${REMOTE_STAGE%.tar}"
    "$PYTHON" scripts/lecture_export.py archive "$OUT" \
        --media-type "$TYPE" --roi-mode "$ROI_MODE" --include-source --archive "$ARCHIVE"

    echo "[INFO] Uploading review bundle to temporary NAS directory: $REMOTE_STAGE"
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" -c "mkdir \"$REMOTE_STAGE\""
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$REMOTE_STAGE" -Tx "$ARCHIVE"

    if [[ "$TYPE" == video ]]; then
        local members file
        members=$(tar -tf "$ARCHIVE")
        # Clear SYSTEM only on files actually present in the archive.
        while IFS= read -r file; do
            [[ "$file" =~ ^slides/(frame_[0-9]+(-uncrop)?\.jpg|timestamps\.json|review\.tsv)$ ]] || continue
            local folder="${file%/*}"
            smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT\\$REMOTE_STAGE\\${folder//\//\\}" \
                -c "setmode \"${file##*/}\" -s"
        done <<< "$members"
    fi

    # No -f: a preexisting lecture directory (possibly already reviewed) must
    # not be replaced. If publication fails, the temporary upload remains
    # for inspection and the local recording is not removed.
    smbclient "$SMB_SHARE" -A "$AUTH" -D "$SMB_OUTPUT" \
        -c "rename \"$REMOTE_STAGE\" \"$JOB_ID\""
    echo "[INFO] Export finished"
)

# After a successful export, a restart during cleanup must not re-download
# the media or overwrite a review edited on the NAS.
if [[ ! -f "$STATUS/export.done" ]]; then
    [[ -r "$AUTH" ]] || fail "SMB authentication file is not readable"
    [[ -x "$PYTHON" ]] || fail "Python interpreter is not executable: $PYTHON"
    command -v smbclient >/dev/null || fail "smbclient is required"
    [[ -d "$SCRATCH_DIR" && -w "$SCRATCH_DIR" ]] || fail "Scratch directory is not writable"
    [[ -s "$LOCAL" ]] || rm -f -- "$STATUS/download.done"
    run_stage download download_media

    if [[ "$TYPE" == video ]]; then
        run_stage slides "$PYTHON" scripts/extract_slides.py "$LOCAL" \
            --output-dir "$OUT" --interval "$SLIDE_INTERVAL" \
            --roi "${ROI_ARGS[@]}" --scratch-dir "$SCRATCH_DIR"
        run_stage ocr "$PYTHON" scripts/quick_ocr.py "$OUT" \
            --backend tesseract --languages "$OCR_LANGUAGES" --psm "$OCR_PSM" --ocr-threads "$OCR_THREADS"
        if [[ "$ROI_MODE" == zoom ]]; then
            run_stage roi run_roi
        fi
        if [[ "$ROI_MODE" == zoom ]]; then
            # Finalize the actual local output, not merely the NAS archive.
            run_stage finalize_layout "$PYTHON" scripts/lecture_export.py finalize "$OUT"
        else
            run_stage prepare_review "$PYTHON" scripts/lecture_export.py review "$OUT" --roi-mode off
        fi
        run_stage prereview "$PYTHON" scripts/prereview_slides.py "$OUT" --roi-mode "$ROI_MODE" --apply
        run_stage publish_slides publish_slides
    fi

    run_stage asr "$PYTHON" scripts/chunked_transcribe.py "$LOCAL" \
        --output-dir "$OUT" --scratch-dir "$SCRATCH_DIR"
    run_stage audit "$PYTHON" scripts/audit_asr.py "$OUT"
    run_stage review "$PYTHON" scripts/flag_asr_review.py --dir "$OUT"
    if [[ "$TYPE" == video ]]; then
        run_stage export export_asr_after_slides
    else
        run_stage export export_to_nas
    fi
fi

run_stage cleanup rm -f -- "$LOCAL"
date -Iseconds > "$STATUS/completed.done"
printf '\n[SUCCESS] %s\n[OUTPUT] %s\n[NAS] %s\\%s\n' "$MEDIA" "$OUT" "$SMB_OUTPUT" "$JOB_ID"
