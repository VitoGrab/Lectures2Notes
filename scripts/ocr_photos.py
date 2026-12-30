"""Standalone local OCR for exercise photos, with optional recording alignment.

Unlike quick_ocr.py this stage does not require or generate a slide timeline.
Its output is deliberately separate from the video slide pipeline: an unknown
photo position must not masquerade as a slide at 00:00.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from _common import (RAPIDOCR_INSTALL_HINT, atomic_write_json, contained_path,
                     die_on_unsafe_path, rapidocr_engine, rapidocr_text_ex)
from media_capture_index import parse_filename_capture, probe_photo, probe_video
from provenance import record as record_provenance
from quick_ocr import derive_density, derive_title_guess, tesseract_text_ex

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
              ".heic", ".heif"}


@dataclass(frozen=True)
class Capture:
    time: datetime
    source: str
    precision: str

    def as_dict(self):
        return {"time": self.time.isoformat(sep=" "), "source": self.source,
                "precision": self.precision}


def capture_from_raw(raw, source, offset=None):
    """Parse EXIF/ISO capture time without assuming a zone or midnight."""
    if not raw:
        return None
    value = str(raw).strip()
    if re.match(r"^\d{4}:\d{2}:\d{2}", value):
        value = value[:10].replace(":", "-") + value[10:]
    match = re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?", value)
    if not match:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None and offset:
            dt = datetime.fromisoformat(value + str(offset).strip())
    except ValueError:
        return None
    return Capture(dt, source, "second" if match.group(1) else "minute")


def filename_capture(path):
    dt, precision = parse_filename_capture(path.stem)
    return Capture(dt, "filename", precision) if dt else None


def photo_capture(path):
    info = probe_photo(str(path))
    original = info.get("creation_tag") == "DateTimeOriginal"
    exif = capture_from_raw(info.get("creation_raw"),
                            "exif_original" if original else "exif_datetime",
                            info.get("creation_offset"))
    if original and exif:
        return exif
    # The generic EXIF DateTime can mean last modification, not exposure.
    return filename_capture(path) or exif


def recording_capture(path, manual_start, manual_duration, original_name=None):
    """Read container tags and duration; a missing clock never blocks OCR."""
    info = {}
    if path:
        try:
            info = probe_video(str(path))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"WARN: could not probe recording: {exc}", file=sys.stderr)
    start = manual_start or capture_from_raw(
        info.get("creation_raw"), info.get("time_source_hint") or "recording_metadata")
    if not start and (path or original_name):
        start = filename_capture(path or Path(original_name))
    duration = manual_duration if manual_duration is not None else info.get("duration_s")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        duration = None
    return start, duration


def normalized_time(dt, zone):
    """For mixed clocks require a user-specified zone; reject DST ambiguities."""
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc)
    if zone is None:
        return dt
    first = dt.replace(tzinfo=zone, fold=0)
    second = dt.replace(tzinfo=zone, fold=1)
    if first.utcoffset() != second.utcoffset():
        # A local timestamp during a DST fold or gap cannot unambiguously
        # specify an instant without an explicit offset.
        return None
    return first.astimezone(timezone.utc)


def align_photo(photo, start, duration, zone, requested):
    if not requested:
        return None, "not_requested"
    if start is None:
        return None, "recording_start_unknown"
    if photo is None:
        return None, "photo_capture_unknown"
    if photo.source == "exif_datetime":
        return None, "photo_capture_unreliable"
    pt, st = normalized_time(photo.time, zone), normalized_time(start.time, zone)
    if pt is None or st is None or ((pt.tzinfo is None) != (st.tzinfo is None)):
        return None, "timezone_unknown_or_ambiguous"
    seconds = (pt - st).total_seconds()
    if seconds < 0:
        return None, "before_recording"
    if duration is not None and seconds > duration:
        return None, "after_recording"
    # This is a clock-based estimate, never a measured synchronization.
    return round(seconds, 3), "estimated" if duration is not None else "estimated_unbounded"


def order_key(path, capture, zone, absolute_order=False):
    # Chronological when clocks are comparable. Mixed aware/naive input with
    # no --timezone is sorted by wall time, not claimed to be synchronized.
    dt = normalized_time(capture.time, zone) if capture else None
    if capture:
        dt = dt if absolute_order and dt else capture.time
    wall = dt.replace(tzinfo=None) if dt else datetime.max
    natural = tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                    for part in re.split(r"(\d+)", path.stem))
    return (capture is None, wall, natural, path.name)


def read_ocr(path, args, engine):
    """Normalize EXIF orientation on a temporary image, never on the original."""
    from PIL import Image, ImageOps

    try:
        with tempfile.TemporaryDirectory(prefix="l2n-photo-") as tmp:
            image_path = str(Path(tmp) / "photo.png")
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                width, height = image.size
                image.save(image_path)
            if args.backend == "tesseract":
                text, confidence, items, error = tesseract_text_ex(
                    image_path, args.languages, args.psm, args.ocr_threads)
            else:
                text, confidence, items, error = rapidocr_text_ex(image_path, engine)
            density = derive_density(items, width, height)
            title = derive_title_guess(items, height)
    except Exception as exc:  # an unreadable image must not drop the rest
        text, confidence, density, title = "", 0.0, 0.0, ""
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    return {"quick_text": text, "quick_title_guess": title,
            "ocr_text_density": round(density, 3), "parse_valid": error is None,
            "ocr_error": error, "model_confidence": round(confidence, 3)}


def write_text(path, photos):
    # The text companion is for humans/LLMs; JSON remains authoritative.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as handle:
            temp = handle.name
            for photo in photos:
                capture = photo["capture"]
                stamp = capture["time"] if capture else "capture time unknown"
                offset = photo["recording_offset_sec"]
                mark = f" | recording +{offset:g}s (estimated)" if offset is not None else ""
                print(f"=== {photo['filename']} | {stamp}{mark} ===", file=handle)
                ocr = photo["ocr"]
                print(ocr["quick_text"] if ocr["parse_valid"] else
                      f"[OCR FAILED: {ocr['ocr_error']}]", file=handle)
                print(file=handle)
        os.replace(temp, path)
    finally:
        if temp is not None and os.path.exists(temp):
            os.unlink(temp)


@die_on_unsafe_path
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images_dir", type=Path, help="directory of original photos")
    ap.add_argument("-o", "--output-dir", type=Path, help="defaults to images_dir")
    ap.add_argument("--backend", choices=("tesseract", "rapidocr"), default="tesseract")
    ap.add_argument("--languages", default="pol+eng")
    ap.add_argument("--psm", type=int, default=11, choices=range(3, 14))
    ap.add_argument("--ocr-threads", type=int, default=4)
    anchor = ap.add_mutually_exclusive_group()
    anchor.add_argument("--recording", type=Path, help="optional original audio/video file")
    anchor.add_argument("--recording-name", help="original recording filename when the media is no longer available")
    ap.add_argument("--recording-start", help="explicit ISO start, e.g. 2026-12-30T09:00:00+01:00; overrides metadata")
    ap.add_argument("--recording-duration-sec", type=float, help="optional known recording duration")
    ap.add_argument("--timezone", help="IANA zone for clocks without an offset, e.g. Europe/Warsaw")
    ap.add_argument("--image-subdir", choices=(".", "photos", "slides"),
                    help="source location relative to the existing lecture package")
    args = ap.parse_args(argv)
    if not args.images_dir.is_dir():
        ap.error("images_dir must be an existing directory")
    if args.recording and not args.recording.is_file():
        ap.error("--recording must be an existing file; use --recording-start for a known start without the original")
    manual_start = capture_from_raw(args.recording_start, "manual")
    if args.recording_start and not manual_start:
        ap.error("--recording-start requires a valid date AND time")
    if args.recording_duration_sec is not None and (
            not math.isfinite(args.recording_duration_sec) or args.recording_duration_sec <= 0):
        ap.error("--recording-duration-sec must be positive and finite")
    if args.recording_duration_sec is not None and not (args.recording or args.recording_name or manual_start):
        ap.error("--recording-duration-sec requires --recording, --recording-name or --recording-start")
    if args.ocr_threads < 1:
        ap.error("--ocr-threads must be positive")
    try:
        zone = ZoneInfo(args.timezone) if args.timezone else None
    except (ValueError, ZoneInfoNotFoundError):
        ap.error("Unknown timezone (install IANA tzdata if necessary)")

    try:
        import PIL  # noqa: F401
    except ImportError:
        ap.error("Pillow is required")
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass

    images = [contained_path(args.images_dir, p.name, what="photo filename")
              for p in args.images_dir.iterdir()
              if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not images:
        ap.error("No supported images in directory (non-recursive)")
    out = args.output_dir or args.images_dir
    out.mkdir(parents=True, exist_ok=True)
    json_path = contained_path(out, "photos_ocr.json")
    contained_path(out, "photos_ocr.json.tmp")
    txt_path = contained_path(out, "photos_ocr.txt")
    contained_path(out, "provenance.json")
    engine = None
    if args.backend == "tesseract":
        if not shutil.which("tesseract"):
            ap.error("Tesseract executable is missing")
        available = subprocess.check_output(["tesseract", "--list-langs"], text=True).splitlines()
        missing = set(args.languages.split("+")) - set(available)
        if missing:
            ap.error(f"Missing Tesseract language packs: {sorted(missing)}")
    else:
        engine = rapidocr_engine()
        if engine is None:
            ap.error(RAPIDOCR_INSTALL_HINT)

    requested = bool(args.recording or args.recording_name or manual_start)
    start, duration = recording_capture(args.recording, manual_start,
                                        args.recording_duration_sec, args.recording_name)
    if requested and start is None:
        print("WARN: recording start unknown; OCR will run without relative timestamps.", file=sys.stderr)
    captures = [(p, photo_capture(p)) for p in images]
    known = [capture for _, capture in captures if capture]
    absolute_order = zone is not None or all(c.time.tzinfo is not None for c in known)
    captures.sort(key=lambda pair: order_key(*pair, zone, absolute_order))
    photos = []
    for path, capture in captures:
        seconds, status = align_photo(capture, start, duration, zone, requested)
        ocr = read_ocr(path, args, engine)
        photos.append({"photo_id": len(photos) + 1, "filename": path.name,
                       "capture": capture.as_dict() if capture else None,
                       "recording_offset_sec": seconds, "alignment_status": status,
                       "ocr": ocr})
        print(f"[{len(photos)}/{len(images)}] {path.name}: "
              f"{len(ocr['quick_text'])} chars, {status}"
              + (f", OCR FAILED: {ocr['ocr_error']}" if not ocr["parse_valid"] else ""))
    failures = sum(not p["ocr"]["parse_valid"] for p in photos)
    aligned = sum(p["recording_offset_sec"] is not None for p in photos)
    result = {"schema": 1, "backend": args.backend,
              "recording": {"filename": args.recording.name if args.recording else (
                                Path(args.recording_name).name if args.recording_name else None),
                            "start": start.as_dict() if start else None,
                            "duration_sec": duration, "timezone": args.timezone} if requested else None,
              "photos": photos}
    if args.image_subdir is not None:
        result["image_directory"] = args.image_subdir
    atomic_write_json(str(json_path), result)
    write_text(txt_path, photos)
    record_provenance(out, "ocr_photos", [json_path, txt_path],
                      images + ([args.recording] if args.recording else []),
                      tool="ocr_photos.py", engine=args.backend,
                      params={"languages": args.languages if args.backend == "tesseract" else None,
                              "psm": args.psm if args.backend == "tesseract" else None,
                              "ocr_threads": args.ocr_threads if args.backend == "tesseract" else None,
                              "recording": result["recording"], "n_ocr_error": failures})
    print(f"Done: {len(photos)} photos; {aligned} aligned; {failures} OCR failures -> {json_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
