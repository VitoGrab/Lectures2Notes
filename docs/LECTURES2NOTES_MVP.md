# Lectures2Notes MVP — local CPU profile

## Development baseline

Debian 13 LXC, Python 3.12 (uv-managed interpreter), FFmpeg, Tesseract with Polish and English language packs. Install Python dependencies from requirements.txt. PyAV is constrained below 19 because Faster Whisper 1.2.1 still uses the removed metadata_errors parameter.

The upstream CLI defaults are retained; use the explicit profile below for Polish recordings.

- ASR: large-v3-turbo, CPU INT8, Polish, sequential, VAD disabled.
- Planned maximum ASR chunk duration: 45 minutes. A 45-minute noisy recording succeeded at 3.69 GiB peak process RSS. Whole three-hour recordings exceeded the 8 GiB LXC cgroup limit.
- Slides: one frame per second, average hash (upstream function name phash_cropped), threshold 40, configurable normalized detection ROI. For the tested Zoom browser recording, 0.25 0.27 0.75 0.935 recovered all five lecture slides. Do not treat this rectangle as universal.
- OCR: Tesseract pol+eng, PSM 11, four threads. RapidOCR remains available. Full-frame OCR is not yet a safe final export; browser and meeting UI can contain personal details and meeting credentials.
- Preserve full representative frames and ambiguous transitions; avoid irreversible semantic deletion.

## Storage

Pass --scratch-dir /dev/shm to ASR and frame extraction. Each invocation creates a private temporary directory and removes it on normal exit; SIGKILL may leave stale directories. Confirm the tmpfs capacity with df -h /dev/shm. Do not place the model cache, source media, final transcripts, representative frames, logs, or resumable job state there. RAM-backed files count toward the LXC memory budget. No silent fallback to disk is provided. Large frame sets can exhaust tmpfs; streaming frame extraction is planned.

The direct upstream ASR command is suitable only for short files until the bounded chunk driver is implemented. Its scratch mode uses a new audio directory on each invocation, avoiding cross-input audio reuse. Keep a distinct persistent output directory per recording and do not run concurrent jobs against it.

Example (for a recording no longer than 45 minutes):

    .venv/bin/python scripts/transcribe_video.py "$MEDIA" --output-dir "$OUT" --lang pl --model large-v3-turbo --device cpu --compute-type int8 --no-batched --scratch-dir /dev/shm

    .venv/bin/python scripts/extract_slides.py "$MEDIA" --output-dir "$OUT" --interval 1 --roi 0.25 0.27 0.75 0.935 --scratch-dir /dev/shm

    .venv/bin/python scripts/quick_ocr.py "$OUT" --backend tesseract --languages pol+eng --psm 11

The CPU thread override is optional; benchmark it before choosing a default.

## Follow-up milestones

1. Bounded ASR chunk driver with persistent checkpoints, source identity, global timestamps and overlap reconciliation; memory isolation via systemd.
2. Presentation content crop and optional OCR cleanup; preserve original frames locally.
3. Timestamp-based export with images and transcript, without requiring local VLM synthesis.
4. Web UI for job submission and downloads; optional SMB import/export to NAS.
5. Optional course classification using recording timestamps and a timetable; explicit handling of ambiguous matches.
6. Optional speaker diarization and target-speaker extraction for noisy classroom recordings.

Do not upload recordings or meeting UI to third-party services automatically. Do not store recording samples or credentials in Git.
