# Classroom exercises: one audio recording and phone photographs

This is an experimental collection profile on top of the established MVP.
It does not change Zoom ROI, SMB lecture batch processing or Whisper settings.
Semantic matching of photographs to the transcript is a later human/LLM
task, not part of Lectures2Notes.

## Input and time evidence

Group files manually, one recording per directory. If there are multiple
recordings from one class, treat them as separate sessions. JPEG, PNG,
WebP and TIFF photographs may be beside the recording or in a photos/
subdirectory. Keep the original media unchanged and outside the WORK/Git
output. Convert HEIC/HEIF and other unsupported phone formats separately,
retaining capture information. Audio extensions include M4A, MP3, WAV,
AAC, OGG/OPUS, FLAC, AMR, 3GP and MP4 with an audio stream.

    input/dermatology-exercise-2026-12-16/
      Track-3 20261216-013252.m4a
      IMG_20261216_013752.jpg
      photos/
        IMG-20261216-WA0001.jpg
        PXL_20261216_004120123.jpg

For audio, use a manually supplied start if present, otherwise full
container creation/date metadata, then a complete date and time in the
filename. Metadata creation time is only a candidate, not proof of when
recording started. Filename and metadata disagreements over 60 seconds
are flagged and all candidates retained. WhatsApp-style WA filenames
do not establish capture time; container timestamps are not trusted by
default for such audio, unless explicitly requested. Filesystem mtime,
date-only names and WhatsApp sequence numbers are never used as times.

Photos use EXIF DateTimeOriginal (including subsecond and UTC offset
tags when available), then full filename timestamps. Supported names include
IMG_YYYYMMDD_HHMMSS, PXL_YYYYMMDD_HHMMSSmmm (UTC), ISO-like names with
separated date/time, and recorder-style YYMMDD_HHMMSS (2000–2099).
By default naive timestamps are interpreted in Europe/Warsaw; explicit
offsets are honored, including midnight and DST transitions. Ambiguous
DST wall times are not guessed. The timezone and candidate timestamps
are recorded in the report.

A photo is a **point event**, not proof that the board remained unchanged
until the next photo. Its offset is capture instant minus audio start,
plus an optional clock correction. A photo with no usable capture time,
unknown audio start or an offset outside the recording retains its image
and OCR, with null timestamps; never clamp it to the beginning/end or
infer times from the order of filenames. Untimed photos follow aligned
photos in deterministic filename order. No semantic matching is attempted.

## Pilot workflow (local files)

First print a read-only plan (JSON) without running OCR or ASR:

    .venv/bin/python scripts/prepare_exercise.py "$INPUT" --plan

If necessary, provide the actual audio start:

    .venv/bin/python scripts/prepare_exercise.py "$INPUT" --plan \
      --audio-start '2026-12-16T01:32:52+01:00'

Optional evidence overrides: --clock-offset adds seconds to all computed
photo offsets; --overrides FILE accepts a JSON map of exact relative photo
names to manually measured seconds into the audio. These are not generated
by the tool. A missing override is valid and leaves unresolved timing null.

    {"photos/IMG-20261216-WA0001.jpg": 315}

Prepare a fresh output directory (use the same timing options as for the
plan):

    .venv/bin/python scripts/prepare_exercise.py "$INPUT" --output-dir "$OUT"

This creates slides/frame_NNNN.jpg, slides/timestamps.json, slides/review.tsv,
source.txt and photo_timing.json. All photos are retained, their EXIF
orientation is applied and the exported JPEG has no EXIF/GPS tags.
Original files stay in the input directory; the manifest records their
SHA-256 and source filenames. The tool does not detect faces, crop the
board, correct perspective or approve images automatically; inspect photos
for private information before committing. A fresh output is required;
existing review decisions are never overwritten by the preparation step.

Then run the same OCR and ASR stages as in the MVP. Set AUDIO to the actual
recording pathname within INPUT.

    .venv/bin/python scripts/quick_ocr.py "$OUT" --backend tesseract --languages pol+eng --psm 11
    .venv/bin/python scripts/chunked_transcribe.py "$AUDIO" --output-dir "$OUT" --scratch-dir /dev/shm
    .venv/bin/python scripts/audit_asr.py "$OUT"
    .venv/bin/python scripts/flag_asr_review.py --dir "$OUT"

The OCR adapter accepts explicit unknown_photo_time entries and preserves
null timestamps. Images with known offsets use first_ts == timestamp
and timing_kind == photo_event. The timestamp_start/end in slides_raw.json
use the same semantics. Unknown time is not a missing image, and all
photos start as pending in review.tsv.

The final WORK package has the standard source layout and adds
photo_timing.json. If a private archive is needed, use:

    ARCHIVE=$(mktemp /dev/shm/exercise-XXXXXX.tar)
    .venv/bin/python scripts/lecture_export.py archive "$OUT" \
      --media-type exercise --archive "$ARCHIVE"

This includes the timing report, all canonical photos, their OCR, the
review TSV and ASR/audit files; it does not include raw audio or originals.
The exercise archive verifies photo identity and timeline/OCR consistency.
No automatic SMB download/upload or multi-directory runner is included
in this pilot. Review and Git import follow the existing workflow.
Unknown timing may be resolved later by an operator or LLM, without
changing the raw evidence or asserting invented timestamps.

## Validation

Test separately from Zoom: EXIF vs filename, metadata fallback and conflicts,
timezone offsets, midnight, WhatsApp files with no usable timestamps,
manual anchors, orientation, preservation of unknown photographs in OCR
and archive, and multiple recordings rejected. Live Android/WhatsApp
samples are needed before promoting the exercise profile to production.
