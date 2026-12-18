"""Recover pre-repair and overlap alternatives from a completed chunked ASR job.

No model inference, media access, or changes to the canonical transcript.
Run after chunked_transcribe.py, including on previously completed jobs.
"""
from __future__ import annotations

import argparse
import difflib
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from _common import contained_path, fmt_hms, write_transcript_lines
from chunked_transcribe import (
    completed_transcript, merge_chunks, read_segments, sha256_file,
)

BACKUP_SUFFIX = re.compile(r"\.bak\.\d{8}-\d{6}$")
SCHEMA = 1


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def transcript_lines(segments):
    return [f"[{fmt_hms(s['start'])}] {s['text'].strip()}\n" for s in segments]


def recording_segment(segment, offset):
    """Project exactly the available source timing onto the recording clock.

    Unlike canonical merging, this audit projection deliberately does not
    clamp or drop segments/words; six decimal places avoid float noise.
    """
    projected = dict(segment)
    for key in ("start", "end"):
        projected[key] = round(offset + float(segment[key]), 6)
    if "words" in projected:
        projected["words"] = [
            dict(w, start=round(offset + float(w["start"]), 6),
                 end=round(offset + float(w["end"]), 6))
            for w in segment["words"]
        ]
    return projected


def item(segment, index, chunk):
    return {
        "segment_index": index,
        "recording_segment": recording_segment(segment, chunk["start"]),
        "chunk_segment": segment,
    }


def revisions(out, final_path, final_segments):
    """Read only saved revisions of the verified successful attempt.

    The plain .bak is the first pre-repair version; timestamped backups
    are subsequent versions written by retranscribe_segment.py.
    """
    backups = []
    plain = final_path.with_name(final_path.name + ".bak")
    if plain.exists() or plain.is_symlink():
        backups.append(plain)
    dated = sorted(final_path.parent.glob(final_path.name + ".bak.*"))
    for path in dated:
        if not BACKUP_SUFFIX.search(path.name):
            raise ValueError(f"Unrecognized backup name: {path.name}")
        backups.append(path)
    result = []
    for path in backups + [final_path]:
        relative = str(path.relative_to(out))
        safe = Path(contained_path(str(out), relative))
        if safe.is_symlink() or not safe.is_file():
            raise ValueError(f"Invalid revision file: {relative}")
        digest = sha256_file(safe)
        segments = final_segments if path == final_path else read_segments(safe)
        if sha256_file(safe) != digest:
            raise ValueError(f"Revision changed during audit: {relative}")
        result.append(({"path": relative, "sha256": digest,
                        "segments": len(segments)}, segments))
    status = ("saved_pre_repair_backup" if plain in backups else
              "earliest_available_backup_only" if backups else
              "no_saved_backup_final_used")
    return result, status


def changes_between(before, after, chunk):
    """Exact segment-level changes, including timing and auxiliary fields."""
    def keys(segments):
        return [json.dumps(s, ensure_ascii=False, sort_keys=True)
                for s in segments]

    matcher = difflib.SequenceMatcher(None, keys(before), keys(after),
                                      autojunk=False)
    return [
        {"operation": tag,
         "before": [item(before[i], i, chunk) for i in range(i1, i2)],
         "after": [item(after[i], i, chunk) for i in range(j1, j2)]}
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    ]


def excluded_segments(segments, chunk, last, duration):
    """Identify non-owned/invalid segments by the canonical merge function.

    Pass a dummy following chunk when necessary to retain the exact
    non-final-chunk ownership rule; no duplicate implementation of it.
    """
    group = [chunk] if last else [chunk, chunk]
    result = []
    for i, segment in enumerate(segments):
        lists = [[segment]] if last else [[segment], []]
        if not merge_chunks(group, lists, duration):
            result.append(item(segment, i, chunk))
    return result


def collect(out):
    manifest_path = Path(contained_path(str(out), "asr_chunks.json"))
    manifest_digest = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or manifest.get("status") != "complete":
        raise ValueError("A completed schema-1 chunked ASR job is required")
    plan = manifest["plan"]
    duration = float(manifest["duration"])
    if not isinstance(plan, list) or not plan or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid chunk plan or duration")
    completed = manifest["completed"]
    if {str(c["id"]) for c in plan} != set(completed):
        raise ValueError("Checkpoint set does not match the chunk plan")
    if [c["id"] for c in plan] != list(range(1, len(plan) + 1)):
        raise ValueError("Invalid chunk order")

    canonical_path = Path(contained_path(str(out), "transcript.json"))
    canonical_digest = sha256_file(canonical_path)
    if canonical_digest != manifest["transcript_sha256"]:
        raise ValueError("Canonical transcript checksum mismatch")
    canonical = read_segments(canonical_path)
    canonical_text = Path(contained_path(str(out), "transcript.txt"))
    if canonical_text.read_text(encoding="utf-8") != "".join(transcript_lines(canonical)):
        raise ValueError("Canonical TXT does not match canonical JSON")
    finals, earliest, chunks = [], [], []
    for i, chunk in enumerate(plan):
        entry = completed[str(chunk["id"])]
        final_segments = completed_transcript(out, entry)
        path = Path(contained_path(str(out), entry["transcript"]))
        versions, status = revisions(out, path, final_segments)
        if versions[-1][0]["sha256"] != entry["sha256"]:
            raise ValueError("Chunk changed during audit")
        finals.append(final_segments)
        earliest.append(versions[0][1])
        transitions = []
        for (old_meta, old), (new_meta, new) in zip(versions, versions[1:]):
            transitions.append({
                "from": old_meta["path"], "to": new_meta["path"],
                "changes": changes_between(old, new, chunk),
            })
        excluded = []
        for meta, segments in versions:
            discarded = excluded_segments(segments, chunk, i == len(plan) - 1, duration)
            if discarded:
                excluded.append({"revision": meta["path"], "segments": discarded})
        chunks.append({
            "chunk": chunk,
            "first_pass_status": status,
            "revisions": [meta for meta, _ in versions],
            "repair_transitions": transitions,
            "excluded_by_canonical_merge": excluded,
        })

    if merge_chunks(plan, finals, duration) != canonical:
        raise ValueError("Canonical transcript differs from recomputed checkpoint merge")
    if (sha256_file(manifest_path) != manifest_digest or
            sha256_file(canonical_path) != canonical_digest or
            canonical_text.read_text(encoding="utf-8") != "".join(transcript_lines(canonical))):
        raise ValueError("Job changed during audit")
    for chunk in chunks:
        for meta in chunk["revisions"]:
            if sha256_file(contained_path(str(out), meta["path"])) != meta["sha256"]:
                raise ValueError("Saved revision changed during audit")

    old = merge_chunks(plan, earliest, duration)
    review = {
        "schema_version": SCHEMA,
        "timebase": "recording_seconds",
        "notes": [
            "The canonical transcript remains unchanged.",
            "transcript_old is reconstructed from the earliest saved revision "
            "of each successful chunk using the canonical midpoint merge.",
            "No saved backup means final text was used; this does not prove "
            "that the original decoder output was identical.",
            "Repair changes and excluded segments are alternatives for review, "
            "not verified speech. Recording timestamps may overlap.",
            "The original chunk-relative segment is retained in each audit item.",
        ],
        "source_manifest_sha256": manifest_digest,
        "canonical_transcript_sha256": canonical_digest,
        "counts": {
            "chunks": len(chunks),
            "chunks_with_saved_backup": sum(
                c["first_pass_status"] != "no_saved_backup_final_used" for c in chunks),
            "canonical_segments": len(canonical),
            "old_segments": len(old),
            "repair_change_blocks": sum(
                len(t["changes"]) for c in chunks for t in c["repair_transitions"]),
            "excluded_segment_versions": sum(
                len(v["segments"]) for c in chunks
                for v in c["excluded_by_canonical_merge"]),
        },
        "chunks": chunks,
    }
    return old, canonical, review


def publish(out, destination):
    """Build a small, immutable audit pack; never overwrite existing evidence."""
    old, canonical, review = collect(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".asr-audit-", dir=destination.parent))
    try:
        write_json(stage / "transcript_old.json", old)
        write_transcript_lines(old, str(stage / "transcript_old.txt"))
        (stage / "transcript.diff").write_text("".join(difflib.unified_diff(
            transcript_lines(old), transcript_lines(canonical),
            fromfile="transcript_old.txt", tofile="transcript.txt")),
            encoding="utf-8")
        write_json(stage / "transcript_review.json", review)
        receipt = {
            "schema_version": SCHEMA,
            "status": "complete",
            "source_manifest_sha256": review["source_manifest_sha256"],
            "canonical_transcript_sha256": review["canonical_transcript_sha256"],
            "files": {p.name: sha256_file(p) for p in sorted(stage.iterdir())},
        }
        write_json(stage / "manifest.json", receipt)
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or not destination.is_dir():
                raise ValueError("Audit destination is not a regular directory")
            expected = set(receipt["files"]) | {"manifest.json"}
            if ({p.name for p in destination.iterdir()} != expected or
                    any(p.is_symlink() or not p.is_file()
                        for p in destination.iterdir()) or
                    json.loads((destination / "manifest.json").read_text(
                        encoding="utf-8")) != receipt or
                    any(sha256_file(destination / name) != digest
                        for name, digest in receipt["files"].items())):
                raise ValueError("Different or damaged audit already exists; use --audit-dir "
                                 "with a new directory (existing evidence retained)")
            print(f"Verified existing audit: {destination}")
        else:
            os.rename(stage, destination)
            print(f"Published audit: {destination}")
        return review["counts"]
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Completed chunked ASR output")
    parser.add_argument("--audit-dir", type=Path,
                        help="New audit destination (default: OUTPUT_DIR/asr_audit)")
    args = parser.parse_args(argv)
    out = args.output_dir.resolve()
    if not out.is_dir():
        parser.error("Completed output directory does not exist")
    destination = args.audit_dir or out / "asr_audit"
    destination = destination.absolute()
    try:
        # Share the driver's lock; do not read a running/partially written job.
        lock_path = contained_path(str(out), ".asr-chunks.lock")
        with open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            counts = publish(out, destination)
        print(json.dumps(counts, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}; canonical transcript left unchanged", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
