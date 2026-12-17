"""Bounded local ASR with durable per-chunk checkpoints (Linux)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from _common import atomic_write_json, contained_path, write_transcript_lines
from transcribe_video import LANG_CHOICES, probe_duration_seconds

SCRIPT = Path(__file__).resolve().with_name("transcribe_video.py")
SCHEMA = 1


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_stat(path):
    st = path.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)


def plan_chunks(duration, chunk_seconds=2700, overlap_seconds=15):
    """Balanced nominal cores; total overlap at each boundary is overlap_seconds."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid media duration")
    if chunk_seconds <= 0 or not 0 <= overlap_seconds < chunk_seconds:
        raise ValueError("Invalid chunk or overlap duration")
    count = math.ceil(duration / chunk_seconds)
    half = overlap_seconds / 2
    cores = [round(duration * i / count, 3) for i in range(count + 1)]
    return [
        {"id": i + 1, "core_start": cores[i], "core_end": cores[i + 1],
         "start": round(max(0, cores[i] - (half if i else 0)), 3),
         "end": round(min(duration, cores[i + 1] + (half if i + 1 < count else 0)), 3)}
        for i in range(count)
    ]


def read_segments(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"No valid transcript segments: {path}")
    for seg in data:
        if not isinstance(seg, dict) or not isinstance(seg.get("text"), str):
            raise ValueError(f"Malformed transcript: {path}")
        s, e = float(seg["start"]), float(seg["end"])
        if not all(map(math.isfinite, (s, e))) or e < s:
            raise ValueError(f"Invalid timestamps: {path}")
    return data


def merge_chunks(chunks, transcripts, duration):
    """Assign segments by midpoint to non-overlapping cores, preserving source files.

    Boundaries are approximate; adjacent independently decoded segments may
    overlap or omit words. Original chunk transcripts remain available for review.
    """
    merged = []
    for i, (chunk, segments) in enumerate(zip(chunks, transcripts, strict=True)):
        start, end = chunk["start"], chunk["end"]
        for original in segments:
            seg = dict(original)
            s = max(start, min(end, start + float(seg["start"])))
            e = max(start, min(end, start + float(seg["end"])))
            if e <= s:
                continue
            midpoint = (s + e) / 2
            if midpoint < chunk["core_start"]:
                continue
            if midpoint >= chunk["core_end"] and i != len(chunks) - 1:
                continue
            seg["start"], seg["end"] = round(s, 2), round(min(e, duration), 2)
            if seg["end"] <= seg["start"]:
                continue
            if "words" in seg:
                words = []
                for word in seg["words"]:
                    w = dict(word)
                    ws = max(s, min(e, start + float(w["start"])))
                    we = max(s, min(e, start + float(w["end"])))
                    if we > ws:
                        w["start"], w["end"] = round(ws, 2), round(we, 2)
                        words.append(w)
                seg["words"] = words
            merged.append(seg)
    return sorted(merged, key=lambda x: (x["start"], x["end"]))


def completed_transcript(out, entry):
    path = Path(contained_path(str(out), entry["transcript"]))
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    return read_segments(path)


def run(args, source, out):
    source_state = source_stat(source)
    fingerprint = {"path": str(source), "size": source_state[0],
                   "sha256": sha256_file(source)}
    if source_stat(source) != source_state:
        raise ValueError("Source changed during hashing")
    duration = probe_duration_seconds(str(source))
    if duration is None:
        raise ValueError("Could not probe source duration")
    duration = round(duration, 3)
    plan = plan_chunks(duration, args.chunk_seconds, args.overlap_seconds)
    settings = {"lang": args.lang, "model": args.model, "cpu_threads": args.cpu_threads,
                "device": "cpu", "compute_type": "int8", "vad": False,
                "word_timestamps": args.word_timestamps,
                "chunk_seconds": args.chunk_seconds, "overlap_seconds": args.overlap_seconds,
                "audio_stream": "0:a:0"}
    # Bind checkpoints to the implementation as well as media and settings.
    implementation = {name: sha256_file(SCRIPT.with_name(name)) for name in
                      ("chunked_transcribe.py", "transcribe_video.py", "retranscribe_segment.py")}
    identity = {"schema": SCHEMA, "source": fingerprint, "duration": duration,
                "settings": settings, "plan": plan, "implementation": implementation}
    manifest_path = str(out / "asr_chunks.json")
    if os.path.exists(manifest_path):
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("Existing job does not match source/settings/code; use a new output directory")
    else:
        if any((out / name).exists() for name in ("transcript.json", "transcript.txt", "chunks")):
            raise ValueError("Output directory already contains ASR data without a chunk manifest")
        manifest = dict(identity, completed={}, status="running")
        atomic_write_json(manifest_path, manifest)
    for entry in manifest["completed"].values():
        completed_transcript(out, entry)
    manifest["status"] = "running"
    atomic_write_json(manifest_path, manifest)
    for chunk in plan:
        key = str(chunk["id"])
        if key in manifest["completed"]:
            print(f"[chunk {key}/{len(plan)}] Reusing verified checkpoint", flush=True)
            continue
        if source_stat(source) != source_state:
            raise ValueError("Source changed during processing")
        print(f"[chunk {key}/{len(plan)}] {chunk['start']:.3f}-{chunk['end']:.3f}s", flush=True)
        chunk_root = Path(contained_path(str(out), "chunks", f"{chunk['id']:04d}"))
        chunk_root.mkdir(parents=True, exist_ok=True)
        # Failed attempts are retained for diagnosis and never reused as successes.
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=chunk_root))
        with tempfile.TemporaryDirectory(prefix="l2n-chunk-", dir=args.scratch_dir) as work:
            wav = Path(work) / "chunk.wav"
            env = dict(os.environ, TMPDIR=work, LECTURE_LOCAL_ONLY="1")
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(chunk["start"]),
                "-i", str(source), "-t", str(round(chunk["end"] - chunk["start"], 3)),
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", str(wav)
            ], check=True, env=env)
            actual = probe_duration_seconds(str(wav))
            expected = chunk["end"] - chunk["start"]
            if actual is None or actual <= 0 or abs(actual - expected) > 1:
                raise ValueError(f"Unexpected extracted audio duration: {actual} vs {expected}")
            cmd = [sys.executable, str(SCRIPT), str(wav), "--output-dir", str(attempt),
                   "--lang", args.lang, "--model", args.model, "--device", "cpu",
                   "--compute-type", "int8", "--no-batched", "--scratch-dir", work]
            if args.cpu_threads is not None:
                cmd += ["--cpu-threads", str(args.cpu_threads)]
            if args.word_timestamps:
                cmd += ["--word-timestamps"]
            subprocess.run(cmd, check=True, env=env)
            transcript = attempt / "transcript.json"
            segments = read_segments(transcript)
            if source_stat(source) != source_state:
                raise ValueError("Source changed during processing")
            manifest["completed"][key] = {
                "transcript": str(transcript.relative_to(out)), "sha256": sha256_file(transcript),
                "segments": len(segments)}
            atomic_write_json(manifest_path, manifest)
        print(f"[chunk {key}/{len(plan)}] Checkpoint saved", flush=True)
    transcripts = [completed_transcript(out, manifest["completed"][str(c["id"])]) for c in plan]
    merged = merge_chunks(plan, transcripts, duration)
    if not merged:
        raise ValueError("Merged transcript is empty")
    atomic_write_json(str(out / "transcript.json"), merged)
    txt_tmp = str(out / "transcript.txt.tmp")
    write_transcript_lines(merged, txt_tmp)
    os.replace(txt_tmp, out / "transcript.txt")
    manifest["status"] = "complete"
    manifest["merged_segments"] = len(merged)
    manifest["transcript_sha256"] = sha256_file(out / "transcript.json")
    atomic_write_json(manifest_path, manifest)
    print(f"[chunked ASR] Complete: {len(merged)} segments from {len(plan)} chunks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scratch-dir", default="/dev/shm")
    parser.add_argument("--lang", choices=LANG_CHOICES, default="pl")
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--chunk-seconds", type=int, default=2700)
    parser.add_argument("--overlap-seconds", type=int, default=15)
    parser.add_argument("--word-timestamps", action="store_true")
    args = parser.parse_args()
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    source = Path(args.media).resolve()
    out = Path(args.output_dir).resolve()
    scratch = Path(args.scratch_dir).resolve()
    if not source.is_file() or not scratch.is_dir():
        parser.error("Source file or scratch directory does not exist")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        parser.error("ffmpeg and ffprobe are required")
    if scratch == out or scratch in out.parents:
        parser.error("Output directory must not be inside scratch")
    args.scratch_dir = str(scratch)
    out.mkdir(parents=True, exist_ok=True)
    try:
        with open(contained_path(str(out), ".asr-chunks.lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args, source, out)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}; completed chunks remain available for resume", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
