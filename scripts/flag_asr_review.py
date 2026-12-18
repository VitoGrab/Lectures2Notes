"""Flag structural ASR anomalies for review of Polish lectures (no correction).

Reads the canonical transcript and, if available, its saved repair/overlap
evidence. Writes asr_suspects.json independently of the upstream English
word-list-based asr_suspects.txt. No audio decoding or model inference.
"""
from __future__ import annotations

import argparse
from collections import Counter
import difflib
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata

from _common import contained_path
from audit_asr import changes_between, revisions
from chunked_transcribe import read_segments, sha256_file

TOOL = "flag_asr_review"
SCHEMA = 1
TOKEN = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)


def tokens(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def script_labels(text):
    """Latin and Greek, including letters with accents, are expected.

    Count other letters, not punctuation, combining marks, digits or symbols.
    NFKC also recognizes mathematical Latin/Greek letter variants.
    """
    unexpected = {}
    groups = ("CYRILLIC", "CJK", "HIRAGANA", "KATAKANA", "HANGUL",
              "BOPOMOFO", "ARABIC", "HEBREW", "DEVANAGARI", "THAI")
    for ch in unicodedata.normalize("NFKC", text):
        if not unicodedata.category(ch).startswith("L"):
            continue
        name = unicodedata.name(ch, "")
        if "LATIN" in name or "GREEK" in name:
            continue
        label = next((g for g in groups if g in name), None)
        if label is None:
            # Superscript phonetic/modifier letters occur in scientific notation.
            if name.startswith("MODIFIER LETTER"):
                continue
            label = "OTHER_NON_LATIN_GREEK"
        unexpected.setdefault(label, []).append(ch)
    return {key: "".join(value) for key, value in sorted(unexpected.items())}


def emit(kind, start, end, **evidence):
    return {"type": kind, "start": round(float(start), 6),
            "end": round(float(end), 6), **evidence}


def canonical_flags(segments, gap_seconds, repeat_words, repeat_phrases,
                    duration=None):
    """Time is recording-relative; indices refer to canonical JSON."""
    flags = []
    ordered = sorted(enumerate(segments), key=lambda x: (x[1]["start"], x[1]["end"]))
    for i, seg in ordered:
        scripts = script_labels(seg["text"])
        if scripts:
            flags.append(emit("unexpected_script", seg["start"], seg["end"],
                              segment_indices=[i], scripts=scripts, text=seg["text"]))

    # Use the running covered endpoint, so overlapping segments cannot create
    # a fictitious gap. Include edge gaps only if total duration is known.
    covered = 0.0 if duration is not None else None
    previous_index = None
    streams = []
    stream = []
    for i, seg in ordered:
        start, end = float(seg["start"]), float(seg["end"])
        if covered is not None and start - covered >= gap_seconds:
            flags.append(emit("transcript_gap", covered, start,
                              duration_s=round(start - covered, 6),
                              gap_kind="leading" if previous_index is None else "internal",
                              preceding_segment=previous_index, following_segment=i))
        if stream and covered is not None and start - covered > 2.0:
            streams.append(stream)
            stream = []
        stream.extend((word, i) for word in tokens(seg["text"]))
        if covered is None or end > covered:
            covered, previous_index = end, i
    if stream:
        streams.append(stream)
    if duration is not None and covered is not None and duration - covered >= gap_seconds:
        flags.append(emit("transcript_gap", covered, duration,
                          duration_s=round(duration - covered, 6),
                          gap_kind="trailing", preceding_segment=previous_index,
                          following_segment=None))

    # Repetition across nearby segments is also useful (e.g. subtitle spam
    # emitted as individual segments). Greedily emit the maximal run once.
    for stream in streams:
        words = [word for word, _ in stream]
        pos = 0
        while pos < len(words):
            best = None
            for width in range(1, min(5, len(words) - pos) + 1):
                phrase = words[pos:pos + width]
                n = 1
                while words[pos + n * width:pos + (n + 1) * width] == phrase:
                    n += 1
                threshold = repeat_words if width == 1 else repeat_phrases
                if n >= threshold and (best is None or n * width > best[0]):
                    best = (n * width, width, n, phrase)
            if best is None:
                pos += 1
                continue
            length, _, n, phrase = best
            indices = list(dict.fromkeys(i for _, i in stream[pos:pos + length]))
            flags.append(emit("repetition", min(segments[i]["start"] for i in indices),
                              max(segments[i]["end"] for i in indices),
                              segment_indices=indices, phrase=" ".join(phrase),
                              repeats=n))
            pos += length
    return flags


def validate_audit(out, audit_dir, canonical_sha):
    """Use only the completed, checksummed review for these exact inputs."""
    receipt_path = Path(contained_path(str(audit_dir), "manifest.json"))
    digest = sha256_file(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    review_path = Path(contained_path(str(audit_dir), "transcript_review.json"))
    review_sha = sha256_file(review_path)
    chunk_manifest = Path(contained_path(str(out), "asr_chunks.json"))
    source_sha = sha256_file(chunk_manifest)
    if (receipt.get("schema_version") != 1 or receipt.get("status") != "complete"
            or receipt.get("canonical_transcript_sha256") != canonical_sha
            or receipt.get("source_manifest_sha256") != source_sha
            or receipt.get("files", {}).get("transcript_review.json") != review_sha):
        raise ValueError("ASR audit is stale, incomplete or damaged; regenerate in a new directory")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if (review.get("schema_version") != 1
            or review.get("canonical_transcript_sha256") != canonical_sha
            or review.get("source_manifest_sha256") != source_sha
            or sha256_file(receipt_path) != digest
            or sha256_file(review_path) != review_sha):
        raise ValueError("ASR audit review does not match the validated receipt")
    return review["chunks"], {"status": "verified_chunk_audit",
                              "review_sha256": review_sha,
                              "receipt_sha256": digest}


def evidence_for(out, segments, digest, audit_dir):
    chunk_manifest = Path(contained_path(str(out), "asr_chunks.json"))
    default_audit = Path(contained_path(str(out), "asr_audit"))
    if chunk_manifest.exists():
        manifest = json.loads(chunk_manifest.read_text(encoding="utf-8"))
        if (manifest.get("schema") != 1 or manifest.get("status") != "complete"
                or manifest.get("transcript_sha256") != digest):
            raise ValueError("Chunked job is incomplete or canonical checksum mismatch")
        duration = float(manifest["duration"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid recording duration")
        chosen = audit_dir or default_audit
        if not chosen.exists():
            if audit_dir is not None:
                raise ValueError("Explicit --audit-dir is missing")
            return [], {"status": "chunk_audit_missing",
                        "note": "Run audit_asr.py and rerun this report for repair/overlap flags."}, duration
        chunks, status = validate_audit(out, chosen, digest)
        return chunks, status, duration
    if audit_dir is not None:
        raise ValueError("--audit-dir requires a completed chunked job")
    # Direct ASR jobs also keep .bak files; their timebase is already global.
    path = Path(contained_path(str(out), "transcript.json"))
    versions, status = revisions(out, path, segments)
    if versions[-1][0]["sha256"] != digest:
        raise ValueError("Direct transcript changed during review")
    transitions = [
        {"from": before_meta["path"], "to": after_meta["path"],
         "changes": changes_between(before, after, {"start": 0.0})}
        for (before_meta, before), (after_meta, after) in zip(versions, versions[1:])
    ]
    return [{"chunk": {"id": None}, "repair_transitions": transitions,
             "excluded_by_canonical_merge": []}], {
                 "status": "direct_" + status,
                 "revisions": [meta for meta, _ in versions]}, None


def repair_flags(chunks, minimum_words, retained_fraction):
    flags = []
    for entry in chunks:
        for transition in entry["repair_transitions"]:
            for change in transition["changes"]:
                before = [s["recording_segment"] for s in change["before"]]
                after = [s["recording_segment"] for s in change["after"]]
                n_before = sum(len(tokens(s["text"])) for s in before)
                n_after = sum(len(tokens(s["text"])) for s in after)
                # A nonempty deletion is always worth review; substantially
                # shorter replacements need enough words to avoid tiny typos.
                if not n_before or not (n_after == 0 or (
                        n_before >= minimum_words and n_after / n_before <= retained_fraction)):
                    continue
                involved = before + after
                flags.append(emit("repair_shortened", min(s["start"] for s in involved),
                                  max(s["end"] for s in involved), chunk_id=entry["chunk"]["id"],
                                  from_revision=transition["from"], to_revision=transition["to"],
                                  before_words=n_before, after_words=n_after,
                                  retained_fraction=round(n_after / n_before, 3),
                                  before=before, after=after))
    return flags


def overlap_flags(chunks, segments, minimum_coverage):
    flags = []
    for i, entry in enumerate(chunks):
        chunk = entry["chunk"]
        for revision in entry["excluded_by_canonical_merge"]:
            for item in revision["segments"]:
                candidate = item["recording_segment"]
                start = max(chunk["start"], float(candidate["start"]))
                end = min(chunk["end"], float(candidate["end"]))
                if end <= start:
                    continue
                midpoint = (start + end) / 2
                if not (midpoint < chunk["core_start"] or (
                        i < len(chunks) - 1 and midpoint >= chunk["core_end"])):
                    continue  # non-ownership, not degenerate/clipped segments
                expected = tokens(candidate["text"])
                if not expected:
                    continue
                related = [(j, s) for j, s in enumerate(segments)
                           if float(s["start"]) < end and float(s["end"]) > start]
                actual = [w for _, s in related for w in tokens(s["text"])]
                matcher = difflib.SequenceMatcher(None, expected, actual, autojunk=False)
                coverage = sum(b.size for b in matcher.get_matching_blocks()) / len(expected)
                if coverage >= minimum_coverage:
                    continue
                flags.append(emit("overlap_divergence", start, end, chunk_id=chunk["id"],
                                  revision=revision["revision"],
                                  candidate_segment=candidate,
                                  canonical_segment_indices=[j for j, _ in related],
                                  canonical_token_coverage=round(coverage, 3)))
    # Identical candidate evidence can occur in multiple saved revisions.
    # Preserve the provenance of each, but avoid duplicate review items.
    grouped = {}
    for flag in flags:
        revision = flag.pop("revision")
        key = json.dumps(flag, ensure_ascii=False, sort_keys=True)
        if key not in grouped:
            grouped[key] = dict(flag, revisions=[])
        grouped[key]["revisions"].append(revision)
    return list(grouped.values())


def build_report(out, audit_dir=None, gap_seconds=30.0, repeat_words=4,
                 repeat_phrases=3, repair_min_words=8, repair_fraction=0.5,
                 overlap_coverage=0.75):
    path = Path(contained_path(str(out), "transcript.json"))
    digest = sha256_file(path)
    segments = read_segments(path)
    # ASR files have numeric timestamps; reject invalid values rather than
    # quietly failing to order them (read_segments validates finiteness).
    for seg in segments:
        if not all(isinstance(seg[k], (int, float)) and not isinstance(seg[k], bool)
                   for k in ("start", "end")):
            raise ValueError("Transcript timestamps must be numeric")
    chunks, evidence, duration = evidence_for(out, segments, digest, audit_dir)
    flags = canonical_flags(segments, gap_seconds, repeat_words, repeat_phrases, duration)
    flags.extend(repair_flags(chunks, repair_min_words, repair_fraction))
    flags.extend(overlap_flags(chunks, segments, overlap_coverage))
    flags.sort(key=lambda f: (f["start"], f["end"], f["type"]))
    if sha256_file(path) != digest:
        raise ValueError("Canonical transcript changed during review")
    counts = dict(sorted(Counter(f["type"] for f in flags).items()))
    return {
        "schema_version": SCHEMA, "tool": TOOL,
        "transcript_sha256": digest, "timebase": "recording_seconds",
        "segment_index_base": 0, "source_segments": len(segments),
        "evidence": evidence,
        "parameters": {
            "gap_seconds": gap_seconds, "repeat_word_count": repeat_words,
            "repeat_phrase_count": repeat_phrases, "repeat_phrase_max_words": 5,
            "repeat_max_segment_gap_seconds": 2.0,
            "repair_min_words": repair_min_words, "repair_fraction": repair_fraction,
            "overlap_min_token_coverage": overlap_coverage,
            "expected_letter_scripts": ["Latin", "Greek"],
        },
        "counts": counts, "total_flags": len(flags),
        "limitations": [
            "Flags are heuristic review cues, not proven ASR errors.",
            "A transcript gap may be silence, a break, or speech not recognized.",
            "Repetition may be intentional; a shorter repair may remove hallucinations.",
            "Overlap disagreement may reflect segmentation differences or noise.",
            "No transcript, audio or saved ASR revision was edited.",
        ],
        "flags": flags,
    }


def publish(out, report):
    dest = Path(contained_path(str(out), "asr_suspects.json"))
    if dest.exists() or dest.is_symlink():
        if dest.is_symlink() or not dest.is_file():
            raise ValueError("Refusing to overwrite nonregular asr_suspects.json")
        previous = json.loads(dest.read_text(encoding="utf-8"))
        if previous.get("tool") != TOOL or previous.get("schema_version") != SCHEMA:
            raise ValueError("Refusing to overwrite an unrelated asr_suspects.json")
    fd, tmp = tempfile.mkstemp(prefix=".asr-suspects-", dir=out)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--gap-seconds", type=float, default=30)
    parser.add_argument("--repeat-words", type=int, default=4)
    parser.add_argument("--repeat-phrases", type=int, default=3)
    parser.add_argument("--repair-min-words", type=int, default=8)
    parser.add_argument("--repair-fraction", type=float, default=0.5)
    parser.add_argument("--overlap-coverage", type=float, default=0.75)
    args = parser.parse_args(argv)
    if (not math.isfinite(args.gap_seconds) or args.gap_seconds <= 0
            or min(args.repeat_words, args.repeat_phrases) < 2
            or args.repair_min_words < 1
            or not 0 <= args.repair_fraction <= 1
            or not 0 <= args.overlap_coverage <= 1):
        parser.error("Invalid review thresholds")
    out = args.dir.resolve()
    if not out.is_dir():
        parser.error("Output directory does not exist")
    try:
        # The chunk driver and audit share this lock. Direct ASR is expected
        # to have finished; checksum validation detects changes during read.
        lock_path = contained_path(str(out), ".asr-chunks.lock")
        with open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = build_report(out, args.audit_dir, args.gap_seconds,
                                  args.repeat_words, args.repeat_phrases,
                                  args.repair_min_words, args.repair_fraction,
                                  args.overlap_coverage)
            dest = publish(out, report)
        print(f"ASR flags: {report['total_flags']} -> {dest}")
        print(json.dumps(report["counts"], ensure_ascii=False))
        if report["evidence"]["status"] == "chunk_audit_missing":
            print("WARNING: chunk audit missing; repair/overlap checks not performed",
                  file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}; transcript left unchanged", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
