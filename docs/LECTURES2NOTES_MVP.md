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

Example (for a recording no longer than 45 minutes):

    .venv/bin/python scripts/transcribe_video.py "$MEDIA" --output-dir "$OUT" --lang pl --model large-v3-turbo --device cpu --compute-type int8 --no-batched --scratch-dir /dev/shm

    .venv/bin/python scripts/extract_slides.py "$MEDIA" --output-dir "$OUT" --interval 1 --roi 0.25 0.27 0.75 0.935 --scratch-dir /dev/shm

    .venv/bin/python scripts/quick_ocr.py "$OUT" --backend tesseract --languages pol+eng --psm 11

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

## Near-term data collection

Keep `transcript.json`, `transcript.txt`, the ASR audit pack when applicable,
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

1. Validate the retrospective ASR audit on a real completed chunked job (priority 0); collect existing source artifacts.
2. Presentation content crop and optional OCR cleanup; preserve original frames locally (see Automated_roi.md).
3. Prepare reviewed JSON/TXT and slide inputs for the separate study repository; defer automatic OOM subdivision and further ASR changes until needed.
4. Web UI for job submission and downloads; optional SMB import/export to NAS.
5. Optional course classification using recording timestamps and a timetable; explicit handling of ambiguous matches.
6. Optional speaker diarization and target-speaker extraction for noisy classroom recordings.

Do not upload recordings or meeting UI to third-party services automatically. Do not store recording samples or credentials in Git.
