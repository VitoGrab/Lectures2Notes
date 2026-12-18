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
are chosen per representative frame, not per recording.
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
directories if different recordings share a date.

    cp .env.example .env
    chmod 600 .env
    # Edit .env and create the configured SMB output parent directory.
    ./process-lecture.sh "lecture 2026-01-02.mkv"

The date is read from YYYY-MM-DD or DD.MM.YYYY in the filename. One distinct
recording per date is supported in each WORK directory; the runner refuses
to mix different recordings. Input is copied from SMB into an atomic local
download. Source recordings on the NAS are not altered. Concurrent runs
for the same local job are locked. Stage completion is tracked under
`WORK/DATE/status/`. A partial job must use the same source/destination
and visual settings. Retrying preserves completed stages and review
decisions. An old completed job is not retroactively recropped or
re-exported by the runner; use the standalone crop stage and
`publish-slide-roi.sh` for existing full-frame NAS jobs.

Video stages: extraction (legacy hash ROI), full-frame OCR, optional Zoom
ROI crop and fresh OCR, slide review queue, chunked ASR, ASR audit, ASR
review flags, NAS publication, local input cleanup. Audio-only files
skip all visual stages. The default `ROI_MODE=zoom` uses the experimental
representative-frame crop; `ROI_MODE=off` explicitly prepares full-frame
images instead (review for meeting UI and personal data before further
sharing). No automatic slide approval or deduplication is performed.
The runner accepts a valid already-published ROI result after a crash,
but verifies its source/crop hashes rather than silently reusing stale
or manually changed images. If validation fails, inspect the existing
ROI result; do not delete the original evidence.

For a Zoom job the separate `slide_roi/` directory remains strictly
internal WORK evidence for checkpoint/hash validation. The private NAS
review bundle uses a single layout:

    DATE/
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

The bundle is an explicit allowlist: ASR chunk checkpoints, raw media, logs,
full-frame OCR and intermediate files stay local. The standalone
`lecture_export.py archive` defaults to crop-only imagery; the runner uses
`--include-source` to include the originals as `*-uncrop.jpg`. The latter
must remain private: study-repository ignore rules must exclude this suffix.
A filename ignore does not approve any proposed crop or prevent personal
information in overlapping overlays. The NAS
must permit creating/renaming directories and editing review files.
The runner uploads into a unique `l2n-upload-*` sibling, applies the
existing SYSTEM-attribute workaround to the exported slide files,
then renames the upload into DATE **without** the overwrite flag.
An existing date directory is never deliberately replaced. A failed
upload/rename leaves the local source and any remote partial directory
for inspection; the runner does not delete remote directories. If a
network failure occurs after server-side rename but before the local
completion marker, verify the existing NAS bundle manually before
resolving the job; subsequent attempts will refuse to replace it.
Only a reported successful publication triggers local-source cleanup.
No live NAS image checksum verification is performed by the runner; keep the
local work evidence. Review all study images for privacy and completeness;
never add the uncropped originals or full-frame OCR to the study repository.

### Convert an existing NAS lecture to the unified layout

For an existing full-frame WORK job with its canonical ROI result, use the
same configuration as the original job:

    .venv/bin/python scripts/crop_zoom_slides.py "$WORK/2025-10-07"
    ./publish-slide-roi.sh 2025-10-07

Skip the crop command if WORK already contains a validated `slide_roi/`.
The publisher compares the remote original source identifier, timeline
and OCR JSON against local evidence, retrieves the existing remote review
and, if present, the matching remote ROI review. It builds a complete
new unified bundle from WORK (including existing ASR outputs), uploads
to a unique temporary sibling and renames it to `2025-10-07-unified`
without overwrite. The original NAS directory remains untouched.
A previously published unified sibling is skipped. A missing or mismatched
source, review or ROI fails rather than mixing recordings. No inference
or media download is involved. Scratch archives remain under
`SCRATCH_DIR` (normally tmpfs). Remote original JPEG hashes are not
downloaded or verified.

For a downloaded existing dual-layout bundle with `slide_roi/`, use:

    .venv/bin/python scripts/lecture_export.py unify "/path/to/old" --destination "/path/to/new"

This validates the original/crop hashes and merges the old review tables
into a new directory, carrying forward existing allowlisted ASR files
without re-transcription. The destination must be fresh. Compare the
result before replacing the old private NAS directory manually. Original
evidence and human reviews are not deleted.

Tests (synthetic artifacts and mocked inference/SMB integration):

    .venv/bin/python -m unittest discover -s tests -p test_l2n_lecture_export.py -v
    .venv/bin/python -m unittest discover -s tests -p test_l2n_process_lecture.py -v

## Near-term data collection

Keep `transcript.json`, `transcript.txt`, `asr_suspects.json`, the ASR audit pack when applicable,
`slides/timestamps.json`, representative JPEGs and `slides_raw.json`.
Collect existing artifacts locally immediately, even before ROI automation.
Review/crop images and remove meeting UI/personal information from OCR
before adding them to a separate private study repository. Do not copy
whole processing directories or commit ambiguous full-screen captures
automatically. Keep processing evidence and backups locally.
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


