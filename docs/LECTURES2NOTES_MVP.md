# Lectures2Notes MVP — local CPU profile

## Development baseline

Debian 13 LXC, Python 3.12 (uv-managed interpreter), FFmpeg, Tesseract with Polish and English language packs. Install Python dependencies from requirements.txt. PyAV is constrained below 19 because Faster Whisper 1.2.1 still uses the removed metadata_errors parameter.

The upstream CLI defaults are retained; use the explicit profile below for Polish recordings.

- ASR: large-v3-turbo, CPU INT8, Polish, sequential, VAD disabled.
- Nominal ASR chunk duration: 45 minutes, plus at most 15 seconds of overlap. A 45-minute noisy recording succeeded at 3.69 GiB peak process RSS. Whole three-hour recordings exceeded the 8 GiB LXC cgroup limit.
- Slides: one frame per second, average hash (upstream function name phash_cropped), threshold 40, configurable normalized detection ROI. For the tested Zoom browser recording, 0.25 0.27 0.75 0.935 recovered all five lecture slides. Do not treat this rectangle as universal.
- OCR: Tesseract pol+eng, PSM 11, four threads. RapidOCR remains available. Full-frame OCR is not yet a safe final export; browser and meeting UI can contain personal details and meeting credentials.
- Preserve full representative frames and ambiguous transitions; avoid irreversible semantic deletion.

## Storage

Pass --scratch-dir /dev/shm to ASR and frame extraction. Each invocation creates a private temporary directory and removes it on normal exit; SIGKILL may leave stale directories. Confirm the tmpfs capacity with df -h /dev/shm. Do not place the model cache, source media, final transcripts, representative frames, logs, or resumable job state there. RAM-backed files count toward the LXC memory budget. No silent fallback to disk is provided. Large frame sets can exhaust tmpfs; streaming frame extraction is planned.

Use the bounded chunk driver for long files. The direct upstream ASR command remains suitable for short files. Its scratch mode uses a new audio directory on each invocation, avoiding cross-input audio reuse. Keep a distinct persistent output directory per recording and do not run concurrent jobs against it.

Example (Zoom screen recording no longer than 45 minutes; run the visual
stages first, then ASR):

    .venv/bin/python scripts/extract_slides.py "$MEDIA" --output-dir "$OUT" --interval 1 --roi 0.25 0.27 0.75 0.935 --scratch-dir /dev/shm

    .venv/bin/python scripts/quick_ocr.py "$OUT" --backend tesseract --languages pol+eng --psm 11

    .venv/bin/python scripts/crop_zoom_slides.py "$OUT" --languages pol+eng --psm 11

    .venv/bin/python scripts/transcribe_video.py "$MEDIA" --output-dir "$OUT" --lang pl --model large-v3-turbo --device cpu --compute-type int8 --no-batched --scratch-dir /dev/shm

The new Zoom ROI stage is optional and can run on a completed lecture without
rerunning ASR or slide extraction. It writes crop proposals, fresh crop OCR,
and a review manifest under `$OUT/slide_roi/`. No original is overwritten;
unknowns retain their original IDs and timing, but deliberately have no
proposed image. Inspect `roi_report.json` and the images before export.
Both the original dark-letterbox profile and a green-bordered share-window
profile are supported. The latter requires a locally confirmed share label,
removes the green perimeter, and optionally trims supported symmetric black
side bars. Dark loading screens remain unknown. A suspected editing ribbon
retains the complete shared application area, including editing controls,
instead of discarding it or trying to crop its internal slide. Both profiles
are first chosen independently per representative frame, not per recording.
The v5 borderless detector handles competing internal photograph edges and
low-contrast slide boundaries using supported broad dark exterior margins.
If geometry still fails, a bounded forward/backward pass may reuse a directly
observed nearby borderless ROI only when the current local green share label,
resolution, boundaries and non-empty content independently validate it.
It never inherits the share state, propagates past an unsupported frame,
or chains inherited anchors. The report identifies inherited geometry and
its source occurrence. See `Automated_roi.md` for the private-image
regression command and limitations.
Some shared-program UI or dark margins can remain; review is still mandatory.
A banner overlapping the slide may require trimming and manual recovery of
obscured content; every crop is marked non-export-eligible pending review.
This is representative-frame analysis, not a complete layout timeline.
A zero-candidate report does not stop audio collection. For a fresh analysis,
select another directory with `--roi-dir slide_roi_v3`. This is an isolated
review result, not an automatic replacement for the runner's default
`slide_roi` directory. For audio-only
recordings skip the three visual steps. See Automated_roi.md, section 2A.

The CPU thread override is optional; benchmark it before choosing a default.

## OCR selected photos in an existing NAS audio job

Copy the preselected images into the existing processed audio directory under
`SMB_OUTPUT`, either directly in that directory or in its `slides/` or
`photos/` subdirectory (exactly one image location per job). The job must
already contain a transcript or an audio file. Run from the repository:

    ./process-photos.sh "2026-12-30"
    ./process-photos.sh "2026-12-30 02" 09:00
    ./process-photos.sh "2026-12-30 02" 09:00:15

The script uses the same trusted `.env`, SMB connection, local WORK and
Tesseract profile as `process-lecture.sh`. It downloads only the selected
images to temporary local storage, runs OCR, and publishes
`photos_ocr.json` and `photos_ocr.txt` alongside the existing transcript.
The JSON identifies the original relative image directory. Original photos
remain untouched on the NAS; local WORK receives the OCR outputs, not a
second copy of the images. No ASR, cropping, deduplication, or slide extraction
occurs.

The optional start clock accepts `HH:MM` or `HH:MM:SS` (also dotted
separators). The date comes from the job name, including suffixed IDs such
as `2026-12-30 02`; if the job is undated, it is inferred only when the
recognized photo filename dates agree. Without a usable date or supplied
start clock, OCR has no relative timeline. Dropbox filenames such as
`2026-12-30 09.15.01.jpg` and `2026-12-30 09.15.01-01.jpg` retain the
same capture timestamp and separate image identities. EXIF DateTimeOriginal
takes priority, with the filename as fallback. The timezone defaults to
Europe/Warsaw; set `PHOTO_TIMEZONE` in `.env` for another recording zone.
Duration is used only if a completed local ASR manifest matches the NAS
transcript checksum; otherwise offsets are estimated and unbounded.

A `review.tsv` is created **in the directory containing the photos**, using
the usual `filename`, `status`, `comment` columns. Every preselected photo
starts as `keep` with an empty comment. Add manual descriptions, e.g.
`table`, `clinical photo`, or any free text. Reruns preserve existing review
rows and comments, append new images as `keep`, and warn about rows for removed
images rather than silently discarding annotations. The NAS review is
canonical; an unchanged local mirror is refreshed, and conflicting local
edits are retained with a warning. A failed OCR run does not replace previous
NAS outputs. Uploads are staged, with previous files restored when possible
on publication failure. Rerun after resolving a failure; do not edit the
review concurrently during publication.

## Standalone photo OCR for audio-only exercises

Process the original images directly, independently of `process-lecture.sh`.
No ASR, frame extraction, ROI, deduplication, or slide timeline is required.

    .venv/bin/python scripts/ocr_photos.py "$PHOTOS"

The default OCR profile is the local CPU profile (Tesseract `pol+eng`,
PSM 11, four threads). Use `--languages`, `--psm`, `--ocr-threads`,
or `--backend rapidocr` if needed. The input folder is scanned non-recursively;
JPEG, PNG, WebP, BMP, TIFF and HEIC/HEIF (with optional pillow-heif) are
supported. EXIF orientation is applied to a temporary OCR image only.

The command writes `photos_ocr.json` (schema 1, per-photo text, confidence,
capture metadata, and OCR/alignment status) and `photos_ocr.txt` (a readable
text companion) into the photo folder by default. Use `-o "$OUT"` to write
them beside an existing transcript instead. Original images, filenames and
ASR files are never modified. The command does not copy photos to the output
folder, publish to SMB, or overwrite the video slide artifacts. Keep the
original photos with the study materials; the OCR rows reference their
original filenames. A rerun refreshes the OCR outputs. An unreadable image
or OCR failure is recorded per photo, processing continues, and the final
exit status is nonzero if any image failed. A successful blank OCR result
is distinct from a failure.

Photo order uses EXIF DateTimeOriginal first, then a timestamp in the
filename (e.g. `IMG_20261230_101501.jpg`), then generic EXIF DateTime
(which may be a modification time). Undated images follow in natural
filename order. File modification time is never used. Default runs do not
assign relative timestamps: `recording_offset_sec` is null.

Optional estimated alignment against an available original audio/video file:

    .venv/bin/python scripts/ocr_photos.py "$PHOTOS" -o "$OUT" \
        --recording "$MEDIA" --timezone Europe/Warsaw

The recording's container creation time is preferred, with a filename
timestamp as fallback. FFprobe also supplies the recording duration.
Use `--timezone` to interpret a clock without a UTC offset when needed;
choose the zone of the devices at the time of recording, not the current
server zone. If timestamps on both sides are naive and no zone is given,
they are compared as local device clocks. When mixing zoned and unzoned
timestamps without a declared zone, no offset is assigned. Photo ordering
in that case is only wall-clock ordering, not a confirmed chronology.

If the original recording is unavailable after processing, use the retained
source filename (when it contains a full timestamp), or give a known start:

    .venv/bin/python scripts/ocr_photos.py "$PHOTOS" -o "$OUT" \
        --recording-name "$(cat "$OUT/source.txt")" --timezone Europe/Warsaw

    .venv/bin/python scripts/ocr_photos.py "$PHOTOS" -o "$OUT" \
        --recording-start 2026-12-30T10:00:00+01:00 \
        --recording-duration-sec 5400 --timezone Europe/Warsaw

A manually supplied start overrides the recording's metadata. A full date
AND time are required; a date alone does not establish a recording start.
Photos before the recording, after its known end, without a usable capture
time, with only generic EXIF DateTime, or with ambiguous clocks keep a null
offset. Every successfully assigned offset is explicitly marked estimated
(`estimated_unbounded` if duration is not known), with capture source and
minute/second precision. Device clocks and creation-time semantics can be
wrong; verify the estimates before using them to ground notes.

The photo outputs are a separate contract from `slides_raw.json`: a photo
is a point-in-time observation, not a continuous slide occurrence. They
are intended for the private study-source workflow alongside transcripts.
Handwriting, poor contrast and perspective distortion may still require
manual review.

## Chunked ASR

    .venv/bin/python scripts/chunked_transcribe.py "$MEDIA" --output-dir "$OUT" --scratch-dir /dev/shm

The driver runs CPU INT8 sequential Polish Turbo by default. It balances nominal 45-minute cores and adds 15 seconds of total overlap per boundary. Audio chunks and decoder scratch are temporary; each successful transcript, attempt log and checksum is persisted in `chunks/` and `asr_chunks.json`. Run the same command to resume. Source content, ASR settings and implementation hashes must match. Failed attempts are retained; they are never treated as completed chunks. Only complete jobs publish the merged transcript. Midpoint-based boundary ownership is heuristic; original chunk transcripts are retained for auditing. Silence-only chunks currently fail explicitly, as does a truncated extracted audio stream. The first audio stream is selected. Use a separate systemd unit with a memory limit if available; automatic OOM subdivision is not implemented yet.

## Priority 0 — Preserve ASR alternatives before collecting lecture data

The successful three-hour noisy recording established bounded ASR end-to-end.
Do not rerun inference just to recover the earlier text. Each successful
chunk attempt retains its final transcript and any pre-repair
`transcript.json.bak` / dated backups created by the retranscription script.
The canonical merge excludes non-owned overlap segments; these are not
necessarily duplicates and may contain meaningful alternative speech.

For an already completed chunked job:

    .venv/bin/python scripts/audit_asr.py "$OUT"

This read-only postprocessing step (apart from writing its own audit pack)
checks the completed manifest, checkpoint and merged transcript checksums,
recomputes the canonical merge, and publishes:

- `asr_audit/transcript_old.json` and `transcript_old.txt`: earliest available
  chunk revision, merged with the same midpoint rule and global timestamps;
  a chunk without a saved backup uses its final version, explicitly flagged.
- `asr_audit/transcript.diff`: unified text diff against the canonical transcript.
- `asr_audit/transcript_review.json`: per-revision exact segment changes
  (before/after including intermediate saved backups), plus every segment
  excluded by canonical overlap ownership or degenerate/clipped timing, with
  both the chunk-local and original-recording timestamps and revision identity.
  Alternatives are evidence for review, not automatically verified speech.
- `asr_audit/manifest.json`: checksums and completion marker.

Keep the canonical transcript, original chunks and backup files. The audit
does not change ASR code, checkpoint identity, audio, or the final transcript.
Rerunning on the same inputs verifies the immutable audit; a changed/damaged
audit requires a new destination via `--audit-dir`. Already missing or
overwritten backups cannot be reconstructed; a missing backup is not proof
that no changes occurred. This utility only audits completed schema-1
chunked jobs, not failed attempts or direct single-file ASR runs.
No model download or audio decoding is involved.

Test:

    .venv/bin/python -m unittest discover -s tests -p test_l2n_asr_audit.py -v

## Priority 0 — Structural ASR review flags

For both direct and chunked Polish ASR jobs, run after successful
transcription (and, if chunked, after `audit_asr.py`):

    .venv/bin/python scripts/flag_asr_review.py --dir "$OUT"

This writes `asr_suspects.json` without modifying the canonical transcript,
running inference or applying corrections. It is independent of the upstream
English-word-list-based `flag_asr_suspects.py` / `asr_suspects.txt` and does
not require a Polish dictionary. The chunk driver already defaults to
`--lang pl` and passes it through to repair; forcing language does not
guarantee that all emitted tokens use the expected alphabet.

Default review cues (heuristics, not confirmed errors):

| Type | Default criterion |
|---|---|
| `unexpected_script` | Letters outside Latin and Greek, including Cyrillic, Han, Kana and Hangul; ignore numbers, punctuation and scientific symbols. |
| `repetition` | Four identical consecutive words or three repetitions of a phrase (2–5 words); examine adjacent segments with gaps at most 2 s. |
| `transcript_gap` | At least 30 s without covered transcript; leading/trailing gaps only when a validated chunk manifest supplies recording duration. |
| `repair_shortened` | Nonempty deletion or a repair block of at least eight source words retaining at most half its former word count. |
| `overlap_divergence` | Non-owned overlap alternative for which less than 75% of its tokens match the overlapping canonical text; deduplicate identical candidates while retaining revision references. |

Thresholds are configurable via `--help`. The report records the canonical
SHA-256, zero-based segment indices, recording-relative time ranges,
criteria, evidence and counts. Gaps may be normal pauses; repetition can be
intentional; repair may correctly remove hallucination; overlap differences
can reflect segmentation. Use flags to guide review, never to automatically
remove speech. Standard Latin/English/Polish vocabulary and Greek symbols
are permitted.

For chunked jobs the report uses the verified `asr_audit/transcript_review.json`
matching the exact canonical transcript and source manifest, including
earlier repair alternatives. A missing audit produces a clearly labelled
canonical-only report and warning; run the audit and repeat the flagging
command. A stale/damaged audit fails explicitly; a new audit destination may
be selected with `--audit-dir`. Direct jobs use existing .bak revisions if
available. No saved backup is not proof of no earlier changes. The report
is regenerable after review; unrelated output files are not overwritten.
Do not start this analysis before transcription has completed.

Test:

    .venv/bin/python -m unittest discover -s tests -p 'test_l2n_asr*.py' -v

## Automated lecture collection from SMB

`process-lecture.sh` is the opt-in local LXC runner. It requires Bash,
GNU coreutils, flock, tar, smbclient and the existing Python environment.
Copy `.env.example` to `.env` and edit the storage paths, SMB locations
and authentication-file path. The file is sourced as trusted Bash
configuration; never source an untrusted file. Keep the actual credentials
in a separate restricted authentication file (e.g. mode 0600), not Git.
The `.env` file and alternate `.env.*` profiles are ignored; the example
is tracked. For multiple subjects, select an absolute configuration path
with `LECTURE_ENV_FILE=/path/to/profile.env` and use distinct WORK
directories for different source/destination profiles.

    cp .env.example .env
    chmod 600 .env
    # Edit .env and create the configured SMB output parent directory.
    ./process-lecture.sh "lecture 2026-01-02.mkv"

For batch collection, pass several source filenames as separate arguments
or use a text file containing one literal filename per line:

    ./process-lecture.sh "lecture 2026-01-02.mkv" "lecture 2026-01-09.mkv"
    ./process-lecture.sh --list /path/to/lectures.txt

The short option `-l` is equivalent to `--list`. Arguments and list files
may be mixed and are processed in the given order. List paths are relative
to the caller's working directory; use UTF-8 (Windows BOM/CRLF accepted).
Blank lines are ignored, filenames with spaces are kept intact, and no
shell expansion is applied to list contents. Each recording runs in an
independent Bash process, sequentially, with the same configuration.
Ordinary failures do not stop the queue; the final summary lists every
recording and its exit status. Already completed jobs count as successes.
A batch exits with status 1 if any job fails, or 0 if all succeed; a single
job retains its own exit code. Invalid arguments or an unreadable list
are rejected before processing. An interrupted or terminated job stops
the queue. Rerunning the batch resumes incomplete jobs and skips completed
recordings without replacing their NAS review.

A valid date is read from YYYY-MM-DD or DD.MM.YYYY in the filename and
used as the lecture ID (e.g. `2026-01-02`). Further recordings for the same
date receive `2026-01-02 02`, `2026-01-02 03`, etc. Missing or invalid dates
use `unknown 01 - original filename without extension`, with numbering
shared by undated recordings. The runner checks both WORK and the NAS
output directory for occupied names. An existing WORK job is identified
by its exact `source.txt` and keeps its ID on retries, even if an earlier
number becomes available. The ID is identical in WORK and on the NAS.
Input is copied from SMB into an atomic local download. Source recordings
on the NAS are not altered. Name allocation is serialized within WORK,
and concurrent runs for the same local job are locked. Stage completion
is tracked under `WORK/LECTURE_ID/status/`. A partial job must use the same
source/destination and visual settings. Retrying preserves completed stages and review
decisions. An old completed job is not retroactively recropped or
re-exported by the runner; use the standalone crop stage and
`publish-slide-roi.sh` for existing full-frame NAS jobs.

Video stages: extraction (legacy hash ROI), full-frame OCR, optional Zoom
ROI crop and fresh OCR, local visual finalization (including the review
queue), global slide pre-review, early NAS slide publication, chunked ASR,
ASR audit, ASR review flags, ASR-only NAS publication, local input cleanup. Audio-only files
skip all visual stages. The default `ROI_MODE=zoom` uses the experimental
representative-frame crop; `ROI_MODE=off` explicitly prepares full-frame
images instead (review for meeting UI and personal data before further
sharing). Automatic duplicate labels are suggestions only, not approval.
The runner accepts a valid already-published ROI result after a crash,
but verifies its source/crop hashes rather than silently reusing stale
or manually changed images. If validation fails, inspect the existing
ROI result; do not delete the original evidence.

For a Zoom job `WORK/LECTURE_ID/` is the canonical study-source package.
The crop engine temporarily generates `slide_roi/`; the runner validates
its hashes and finalizes WORK before ASR. The private NAS review copy
uses the very same filenames, IDs, JSON and review table:

    LECTURE_ID/
      slides-ready.json             (NAS-only visual publication marker)
      source.txt
      transcript.json
      transcript.txt
      asr_suspects.json
      asr_audit/
      roi_report.json
      slides_raw.json              (crop OCR and missing-frame placeholders)
      slides/
        timestamps.json
        review.tsv
        frame_0001.jpg             (crop proposal)
        frame_0001-uncrop.jpg      (original)
        frame_0002-uncrop.jpg      (no safe crop for occurrence 2)

The review table is generated after ROI and crop OCR; the crop engine
does not read or write it. It has columns `filename`, `status`, `comment`
and a row for every original occurrence, identified by its canonical
`frame_NNNN.jpg` name. Crop proposals start as `pending`; unknown ROI
starts as `discard` with comment `ROI: no crop`. Unknown occurrences retain
their timeline, OCR placeholder and original JPEG, but no canonical
JPEG until an operator creates a crop. Existing explicit human decisions
and comments are retained; if the old original and crop review disagree,
the explicit crop review takes precedence and the original decision is
recorded in the comment. A manual keep without a crop is reported as a
warning. Missing final comment fields are accepted. Mismatched review
filename sets fail; no old review is silently overwritten. No row deletes an
image or changes the timeline. Zero crops still produces a complete review
table and collects audio. A human must review crop proposals and recover
any essential missing image before sharing. The report's `export_eligible=false`
remains unchanged; the NAS is a private review queue.

### Global pre-review

After visual finalization, `scripts/prereview_slides.py OUT --apply`
compares every canonical candidate pair, including nonadjacent repetitions.
The pre-review uses normalized RGB pixel differences at two resolutions
(192x144 and 384x288), global and local tile checks, and aspect ratio.
Near-identical images may match despite small brightness, resampling, cursor,
player-control or OCR differences. Detailed checks protect localized changes
and the central footer; contradictory OCR quantities with matching units block
merging. For near-identical textless slides, a narrow native-resolution
check can identify a relocated white arrow pointer: two matching small
arrow shapes are required, with no additional strong changes elsewhere.
This is not a general relaxation of the clinical-detail checks.
Compatible OCR remains useful for text and progressive text reveal.
Strong visual evidence is required for textless slides; different clinical
photographs, including newly revealed photos, should remain separate.
Conservative complete-link groups prevent a chain of weak similarities from
collapsing distinct slides. The latest member is proposed as `keep`, earlier
ones as `duplicate` with a reference to that filename. Progressive text reveal
is accepted only when the later image appears to retain the earlier evidence.

Automatic keep and duplicate comments use the stable `auto:` prefix.
Existing versioned comments remain valid and are not rewritten.
Duplicate comments include the visual similarity to their representative.
For each kept group, the comment lists up to three other kept representatives
with at least 75% visual similarity (highest scores first). The percentage is
the share of coarse RGB pixels whose maximum channel difference is at most
25/255; it is **not** confidence, OCR agreement, or evidence of equivalent
clinical content. A visually similar slide can have different images or text.
In particular, animations and common slide templates can score highly without
being duplicates. For kept groups below 75% coarse similarity, with at
least one unreliable OCR result and no explicit quantity conflict, a second
pass tests scale and translation of a textured image patch and checks RGB
and edge agreement across the overlap. Up to three `similar (zoom/pan)`
hints report the percentage of overlapping pixels within RGB tolerance 30
and the coverage of each frame (own/other). These hints **never** merge
groups or change a status. Flat images and extreme or nonuniform
transformations may remain unmatched. All originals, crops, OCR and
timeline occurrences remain;
existing explicit local human decisions are preserved. Thresholds are
heuristics, not a medical-image equivalence test or a substitute for review.

Regression benchmarks (private study-source images are not stored in this
repository):

- Pathophysiology, 2026-11-17: 11 occurrences -> 5 keep, 1 duplicate, 5 discard
  (resampled clinical-slide return 1013 -> 1031).
- Dermatology, 2025-11-04, study repo commit `314fc96664dc4105e1a525aa2dffa8bb9f4677b7`:
  90 occurrences -> 64 keep, 13 duplicate, 13 discard, vs. 74/3/13 with the initial algorithm.
  All 13 pairs agreed with the prior review or the user's additional
  confirmations, allowing a different representative within the same group.
  The complex image reveal ending in 0947 remains a manual-review candidate
  (0917: 80.3% visual similarity), not a merged animation group.
  Benchmark read only retained crops and verified their hashes; local WORK
  still requires the retained originals for normal validation.
  Zoom/pan hints and cursor-only matching preserve the same 90 statuses.
- Additional image-only samples: seven zoom/pan views all retain `keep`
  and receive aligned hints. Two near-identical views (2217 and 2222),
  differing mainly by cursor motion, produce `duplicate` and `keep`
  respectively, using empty OCR. Tests use supplied WebP samples
  re-encoded as JPEG; the original recording and OCR were not re-run.

For already processed WORK packages, without touching `review.tsv`:

    ./prereview-slides.sh 2025-10-07 2025-10-14 "2025-10-14 02"
    ./prereview-slides.sh --all

The helper accepts the full lecture ID (quote IDs containing spaces),
including `unknown ...` IDs. It compares local and NAS source/visual
metadata and sends only `slides/review.auto.tsv`, with no overwrite of a different existing
alternate file. The default name does not contain an algorithm version.
If an earlier automatic review differs, keep it and choose a descriptive
name for the new proposal (including when the earlier file has human edits):

    ./prereview-slides.sh --output-name review.auto-recheck.tsv --all

It accepts unified or full-frame packages; finalize old split ROI packages first. Use `--nas-unified` if the NAS review copy has
the LECTURE_ID-unified suffix. The local-only equivalent is:

    .venv/bin/python scripts/prereview_slides.py "$OUT" --output-name review.auto-recheck.tsv

Use `--roi-mode off` for explicitly full-frame packages. The alternate
table is a fresh proposal, independent of prior human decisions; review
and transfer the desired decisions into the authoritative `review.tsv`.


Finalization stages the new layout using hard links to the existing JPEGs
and metadata. It validates the originals, crops, timeline, OCR and review
before publication, then removes the obsolete split directory and old
full-frame OCR. Interrupted renames are recoverable by invoking finalization
again; never copy an incomplete WORK job into the study repository.
ASR artifacts and stage markers are not rewritten.

The NAS archive uses an explicit allowlist: ASR chunk checkpoints, raw
media, logs and intermediate files stay local. The standalone
`lecture_export.py archive` defaults to crop-only imagery; the runner uses
`--include-source` to include the originals as `*-uncrop.jpg`. The latter
must remain private: study-repository ignore rules must exclude this suffix.
A filename ignore does not approve any proposed crop or prevent personal
information in overlapping overlays. The intended study workflow is:

1. Run Lectures2Notes; the NAS review queue is available before ASR starts.
   Leave the generated WORK TSV unchanged and allow ASR to finish.
2. Move/copy the completed `WORK/LECTURE_ID/` directory into the appropriate
   subject under the study repository (on the LXC, normally
   `/srv/lectures2notes/output`). The study repo ignores originals and
   local processing state; inspect staged files for unintended private data.
   Commit the source artifacts.
3. Review the matching NAS images from the Windows GUI and edit
   `slides/review.tsv` there. Transfer just the reviewed TSV to the same
   recording path in the study repository and commit that update.
4. Begin LLM analysis only after review. Missing canonical JPEGs and
   rejected/duplicate occurrences retain their time and transcript; only
   approved, existing crops should be embedded. If a new manual crop is
   needed, transfer that image and any corresponding OCR correction too.

The NAS is a review copy, not the upstream source of the study repository.
The runner does not commit, push or import human edits automatically. The NAS
must permit creating/renaming directories and editing review files.
For video, the runner first uploads slide artifacts and `slides-ready.json`
to a unique temporary NAS sibling and applies the SYSTEM-attribute workaround.
It renames that sibling into DATE without overwrite; the marker identifies
the immutable visual artifacts, deliberately excluding the editable TSV.
The expensive ASR stage starts only after this publication succeeds. After
ASR, a separate allowlisted archive is staged and only transcript and audit
artifacts are moved into DATE. Existing byte-identical ASR files can be
reused on retry; different ones fail closed. No visual or review file is
uploaded in the second phase. Audio-only jobs still use the original
single-bundle publication. Legacy remote date directories without the marker
are not replaced; inspect them manually and use the retrospective helper
for already completed jobs. Failed temporary NAS upload directories can be
left for inspection. Only successful final publication triggers local-source
cleanup.
No live NAS image checksum verification is performed by the runner; keep the
local work evidence. Review all study images for privacy and completeness;
never add the uncropped originals or full-frame OCR to the study repository.

### Finalize an existing WORK lecture without re-transcription

For an old full-frame WORK job with no ROI result, first generate proposals:

    .venv/bin/python scripts/crop_zoom_slides.py "$WORK/2025-10-07"

If the canonical `slide_roi/` result already exists, skip that command.
Then finalize in place:

    .venv/bin/python scripts/lecture_export.py finalize "$WORK/2025-10-07"

The existing ASR outputs, originals and local review decisions are retained.
The old full-frame OCR and split ROI staging directory are removed only
after the new layout passes validation. A valid finalized WORK directory
can be finalized again without overwriting its review. Unexpected extra
files within the managed visual directories are refused rather than deleted.
Alternative experimental ROI directories must be handled separately.

If a fresh NAS review copy is needed:

    ./publish-slide-roi.sh 2025-10-07

The publisher creates a new `2025-10-07-unified` sibling without overwriting
the previous remote package. With finalized WORK, it publishes the exact
local review; previous human decisions on the old NAS remain there and
must be transferred separately. The legacy split-WORK compatibility path
still verifies the old original metadata and merges remote review tables.
If preserving old NAS decisions in the new review copy matters, use the
legacy publisher before in-place finalization, or transfer those decisions
manually. No ASR or video decoding is involved.

For an existing downloaded split bundle, `lecture_export.py unify OLD
--destination NEW` remains a non-destructive alternative to finalization.

### Re-run ROI using retained originals

    .venv/bin/python scripts/lecture_export.py recrop "$WORK/2025-10-07" \
      --destination "$WORK/2025-10-07-recrop" --languages pol+eng --psm 11

This verifies the current finalized package, reconstructs the pre-crop
timeline from the existing occurrence metadata, regenerates full-frame
OCR on the retained `*-uncrop.jpg` originals and runs the same Zoom ROI
engine. It finalizes a **new** sibling, copies available ASR artifacts
unchanged and leaves the prior package intact. Changed previously accepted
crops are queued for re-review with their prior decision preserved in the
comment. No media extraction or ASR is required. The operation cannot recover
a slide absent from the original extraction. A recovered frame previously
marked only `discard / ROI: no crop` becomes `pending`, without overriding
an explicit human decision. The v5 Zoom profile retains the v4 green-background
fix and improves borderless photo-edge recovery and bounded ROI inheritance.
See the 2026-12-20 and 2026-12-28 regressions in `Automated_roi.md`.

Tests (synthetic artifacts and mocked inference/SMB integration):

    .venv/bin/python -m unittest discover -s tests -p test_l2n_lecture_export.py -v
    .venv/bin/python -m unittest discover -s tests -p test_l2n_process_lecture.py -v

## Near-term data collection

Keep `transcript.json`, `transcript.txt`, `asr_suspects.json`, the ASR audit pack when applicable,
`slides/timestamps.json`, representative JPEGs and `slides_raw.json`.
For audio-only exercises also keep `photos_ocr.json`, `photos_ocr.txt` and
the original exercise photos if collected.
Move/copy only completed, finalized WORK packages into the separate private
study repository. Exclude the originals and processing intermediates
through its ignore rules; inspect staged files. Review the NAS copy, then
commit the updated review TSV before LLM analysis. Keep uncropped images
locally for correction; never publish full-frame images or OCR to Git.
The separate LLM study project will produce the Markdown files, group
lectures by subject and maintain cumulative exam summaries, evidence-linked
exam hints and predicted questions. The LXC does not generate Markdown.

## Follow-up milestones

1. Validate the retrospective ASR audit and structural review flags on a real completed chunked job (priority 0); collect existing source artifacts.
2. ROI-Z0 passed the initial production LXC checks on bordered (52/70 proposals,
   matching the prior manual review) and unbordered (6/11 proposals) Zoom
   recordings. Use review-assisted collection now; improve bounded extraction
   and timeline-aware ROI later (see Automated_roi.md, section 2A).
3. Prepare reviewed JSON/TXT and slide inputs for the separate study repository; defer automatic OOM subdivision and further ASR changes until needed.
4. Web UI for job submission and downloads; optional SMB import/export to NAS.
5. Optional course classification using recording timestamps and a timetable; explicit handling of ambiguous matches.
6. Optional speaker diarization and target-speaker extraction for noisy classroom recordings.

Do not upload recordings or meeting UI to third-party services automatically. Do not store recording samples or credentials in Git.


