"""Align phone photos to one classroom audio recording without inventing timing."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from PIL import Image, ImageOps
from _common import fmt_hms

AUDIO = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".flac", ".amr", ".3gp", ".mp4"}
PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
UNSUPPORTED = {".heic", ".heif", ".avif", ".dng", ".raw"}
# Common recorder/camera names, ISO-like and compact; date only is not a time.
NAME_TIMES = (
    re.compile(r"(?<!\d)(\d{4})[-_.]?(\d{2})[-_.]?(\d{2})[ T_\-]+(\d{2})[:._-]?(\d{2})[:._-]?(\d{2})(\d{3})?(?!\d)"),
    re.compile(r"(?<!\d)(\d{2})[.-](\d{2})[.-](\d{4})[ T_\-]+(\d{2})[:._-]?(\d{2})[:._-]?(\d{2})(\d{3})?(?!\d)"),
    # Samsung Voice Recorder-style YYMMDD_HHMMSS (21st-century recordings).
    re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})[ _-]+(\d{2})(\d{2})(\d{2})(\d{3})?(?!\d)"),
)
WA_NAME = re.compile(r"(?:^|[-_])WA\d+(?:\D|$)", re.I)
UTC = timezone.utc


def localize(value, zone):
    """Reject ambiguous/nonexistent wall times rather than choosing a DST fold."""
    if value.tzinfo is not None:
        return value.astimezone(UTC)
    candidates = set()
    for fold in (0, 1):
        instant = value.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        if instant.astimezone(zone).replace(tzinfo=None) == value:
            candidates.add(instant)
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous or nonexistent local time: {value}; specify an explicit UTC offset")
    return candidates.pop()


def parse_timestamp(value, zone):
    if not isinstance(value, str):
        raise ValueError("No timestamp")
    value = value.strip().rstrip("\x00")
    # EXIF uses YYYY:MM:DD, while container tags normally use ISO 8601.
    value = re.sub(r"^(\d{4}):(\d{2}):(\d{2})", r"\1-\2-\3", value)
    if not re.search(r"[T ]\d{2}:\d{2}:\d{2}", value):
        raise ValueError("Date without time")
    return localize(datetime.fromisoformat(value.replace("Z", "+00:00")), zone)


def filename_timestamp(filename, zone):
    for i, pattern in enumerate(NAME_TIMES):
        m = pattern.search(filename)
        if not m:
            continue
        a, b, c, h, minute, second, millis = m.groups()
        y, mo, d = (a, b, c) if i == 0 else (c, b, a) if i == 1 else ("20" + a, b, c)
        dt = datetime(*map(int, (y, mo, d, h, minute, second)), int(millis or 0) * 1000)
        return localize(dt, zone)
    return None


def exif_capture(path, zone):
    with Image.open(path) as image:
        exif = image.getexif()
        nested = exif.get_ifd(34665) if 34665 in exif else {}
        original = nested.get(36867, exif.get(36867))
        if not original:
            return None
        offset = nested.get(36881, exif.get(36881, ""))
        subsecs = nested.get(37521, exif.get(37521, ""))
        value = str(original).strip().rstrip("\x00")
        fraction = str(subsecs).strip().rstrip("\x00")
        if fraction.isdigit():
            value += "." + fraction[:6]
        if offset:
            value += str(offset).strip().rstrip("\x00")
        return parse_timestamp(value, zone)


def probe_audio(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30)
    data = json.loads(result.stdout)
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise ValueError("No audio stream in recording")
    duration = float(data["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid recording duration")
    tags = {}
    for source in (streams[0].get("tags", {}), data["format"].get("tags", {})):
        tags.update({k.lower(): v for k, v in source.items()})
    return duration, tags


def iso(value):
    return value.isoformat() if value is not None else None


def safe_candidate(callback, warnings, label):
    try:
        return callback()
    except (ValueError, OverflowError) as exc:
        warnings.append(f"{label}: {exc}")
        return None


def plan(root, zone, photo_zone, audio_start=None, clock_offset=0.0, overrides=None,
         trust_whatsapp_metadata=False):
    overrides = {} if overrides is None else overrides
    if not math.isfinite(clock_offset):
        raise ValueError("Clock offset must be finite")
    if not root.is_dir():
        raise ValueError("Expected an exercise directory")
    entries = list(root.iterdir())
    if (root / "photos").is_dir():
        if (root / "photos").is_symlink():
            raise ValueError("Symlinked photos directory is not supported")
        entries += list((root / "photos").iterdir())
    media = [p for p in entries if p.suffix.lower() in AUDIO | PHOTOS | UNSUPPORTED]
    if any(p.is_symlink() or not p.is_file() for p in media):
        raise ValueError("Media must be ordinary files, not symlinks or directories")
    unsupported = [str(p.relative_to(root)) for p in media if p.suffix.lower() in UNSUPPORTED]
    if unsupported:
        raise ValueError(f"Convert unsupported photos to JPEG/PNG preserving capture information: {unsupported}")
    audio = [p for p in media if p.suffix.lower() in AUDIO]
    photos = sorted((p for p in media if p.suffix.lower() in PHOTOS),
                    key=lambda p: p.relative_to(root).as_posix())
    if len(audio) != 1 or not photos:
        raise ValueError("Expected exactly one audio recording and at least one photo in the directory (photos/ optional)")
    audio = audio[0]
    duration, tags = probe_audio(audio)
    warnings = []
    filename_time = safe_candidate(lambda: filename_timestamp(audio.stem, zone), warnings, "Audio filename")
    candidates = {}
    for key in ("com.apple.quicktime.creationdate", "creation_time", "date"):
        if key in tags:
            candidate = safe_candidate(lambda: parse_timestamp(tags[key], zone), warnings, key)
            if candidate is not None:
                candidates[key] = candidate
    metadata = next(iter(candidates.values()), None)
    if filename_time and metadata and abs((filename_time - metadata).total_seconds()) > 60:
        warnings.append("Audio filename and container metadata disagree by over 60 seconds; confirm the recording start or use --audio-start")
    if audio_start:
        start, method = parse_timestamp(audio_start, zone), "manual"
    elif metadata and (not WA_NAME.search(audio.stem) or trust_whatsapp_metadata):
        start, method = metadata, "container_metadata_candidate"
        warnings.append("Container creation time may be recording end, encoding or export time; verify before relying on alignment")
    elif filename_time:
        start, method = filename_time, "filename"
    else:
        start, method = None, "unknown"
        warnings.append("No reliable audio start; supply --audio-start if known. Photos remain unaligned.")
    names = {p.relative_to(root).as_posix() for p in photos}
    if not isinstance(overrides, dict) or set(overrides) - names:
        raise ValueError("Timing overrides must map exact relative photo filenames to seconds")
    rows = []
    for path in photos:
        rel = path.relative_to(root).as_posix()
        notes = []
        # PXL_* filenames use UTC; the explicit filename timezone option is
        # useful for other camera naming conventions. EXIF wall time uses zone.
        name_zone = UTC if path.name.upper().startswith("PXL_") else photo_zone
        image_time = safe_candidate(lambda: exif_capture(path, zone), notes, "EXIF")
        name_time = safe_candidate(lambda: filename_timestamp(path.stem, name_zone), notes, "Photo filename")
        if image_time and name_time and abs((image_time - name_time).total_seconds()) > 60:
            notes.append("EXIF and filename disagree by over 60 seconds; EXIF preferred")
        captured = image_time or name_time
        source = "exif_original" if image_time else "filename" if name_time else "unknown"
        measured = (captured - start).total_seconds() + clock_offset if captured and start else None
        if rel in overrides:
            value = overrides[rel]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= duration:
                raise ValueError(f"Manual timing for {rel} must be within the recording")
            seconds, status = float(value), "manual"
        elif measured is None:
            seconds, status = None, "unknown_photo_time" if captured is None else "unknown_audio_start"
        elif not 0 <= measured <= duration:
            seconds, status = None, "outside_recording"
        else:
            seconds, status = measured, "candidate"
        rows.append({"source_filename": rel, "capture_time_utc": iso(captured),
                     "capture_time_source": source, "filename_time_utc": iso(name_time),
                     "exif_time_utc": iso(image_time), "computed_offset_s": measured,
                     "offset_s": round(seconds, 3) if seconds is not None else None,
                     "timing_status": status, "warnings": notes})
    rows.sort(key=lambda r: (r["offset_s"] is None,
                             r["offset_s"] if r["offset_s"] is not None else 0,
                             r["source_filename"]))
    for i, row in enumerate(rows, 1):
        row["filename"] = f"frame_{i:04d}.jpg"
    return {"schema": 1, "kind": "classroom_photos", "audio_filename": audio.relative_to(root).as_posix(),
            "audio_duration_s": duration, "audio_start_utc": iso(start), "audio_start_source": method,
            "audio_filename_time_utc": iso(filename_time),
            "audio_metadata_candidates": {k: iso(v) for k, v in candidates.items()},
            "timezone": str(zone), "photo_filename_timezone": str(photo_zone),
            "clock_offset_s": clock_offset, "warnings": warnings, "photos": rows}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(root, destination, report):
    # No in-place updates: never write into the input or replace a reviewed job.
    if destination.exists() or destination.is_symlink():
        raise ValueError("Output exists; choose a fresh directory, or resume the downstream stages")
    if root == destination or root in destination.parents:
        raise ValueError("Output must be outside the input directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".exercise-", dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        slides = stage / "slides"
        slides.mkdir(parents=True)
        timeline = []
        with (slides / "review.tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(("filename", "status", "comment"))
            for i, row in enumerate(report["photos"], 1):
                source = root / row["source_filename"]
                target = slides / row["filename"]
                row["source_sha256"] = sha(source)
                with Image.open(source) as image:
                    upright = ImageOps.exif_transpose(image).convert("RGB")
                    # Re-encode without EXIF/GPS; source photos stay untouched.
                    upright.save(target, "JPEG", quality=95, subsampling=0)
                if sha(source) != row["source_sha256"]:
                    raise ValueError(f"Photo changed during import: {source.name}")
                row["output_sha256"] = sha(target)
                seconds = row["offset_s"]
                timeline.append({"slide": i, "filename": row["filename"], "group_size": 1,
                                 "first_ts": seconds, "timestamp": seconds,
                                 "time_str": fmt_hms(seconds) if seconds is not None else "unknown",
                                 "timing_kind": "photo_event" if seconds is not None else "unknown_photo_time"})
                writer.writerow((row["filename"], "pending",
                                 f"Timing: {row['timing_status']}; see photo_timing.json"))
        dump(slides / "timestamps.json", timeline)
        dump(stage / "photo_timing.json", report)
        (stage / "source.txt").write_text(report["audio_filename"] + "\n", encoding="utf-8")
        if destination.exists() or destination.is_symlink():
            raise ValueError("Output appeared while preparing photos")
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--plan", action="store_true", help="Print timing report; write nothing")
    target.add_argument("--output-dir", type=Path, help="Fresh WORK directory")
    parser.add_argument("--timezone", default="Europe/Warsaw", help="Timezone for naive audio/EXIF timestamps")
    parser.add_argument("--photo-filename-timezone", help="Override naive photo filename timezone (PXL remains UTC)")
    parser.add_argument("--audio-start", help="Explicit recording start, ISO datetime with seconds")
    parser.add_argument("--clock-offset", type=float, default=0, help="Seconds added to computed photo offsets")
    parser.add_argument("--overrides", type=Path, help="JSON object mapping relative photo filenames to recording seconds")
    parser.add_argument("--trust-whatsapp-metadata", action="store_true")
    args = parser.parse_args()
    try:
        root = args.input_dir.resolve(strict=True)
        zone = ZoneInfo(args.timezone)
        photo_zone = ZoneInfo(args.photo_filename_timezone) if args.photo_filename_timezone else zone
        overrides = json.loads(args.overrides.read_text(encoding="utf-8-sig")) if args.overrides else {}
        report = plan(root, zone, photo_zone, args.audio_start, args.clock_offset,
                      overrides, args.trust_whatsapp_metadata)
        if args.plan:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            if args.output_dir.is_symlink():
                raise ValueError("Output must not be a symlink")
            prepare(root, args.output_dir.resolve(), report)
            matched = sum(p["offset_s"] is not None for p in report["photos"])
            print(f"[OK] {matched}/{len(report['photos'])} photos timed; all retained in {args.output_dir}")
            for warning in report["warnings"]:
                print(f"[WARN] {warning}")
    except (OSError, ValueError, KeyError, TypeError, ZoneInfoNotFoundError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
