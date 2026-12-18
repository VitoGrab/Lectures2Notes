"""Experimental, non-destructive Zoom crop proposals after slide extraction/OCR.

Usage: python scripts/crop_zoom_slides.py OUT --languages pol+eng
No audio processing, no image reconstruction, no automatic export approval.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

from _common import contained_path, safe_basename, fmt_hms, laplacian_variance
from quick_ocr import (derive_density, derive_title_guess, file_size_kb,
                       tesseract_text_ex)
from zoom_roi import propose, read_banner


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def source_path(root: Path, name: str) -> Path:
    p = Path(contained_path(root, name))
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"Missing or nonregular source: {name}")
    return p


def read_inputs(root: Path):
    slides = Path(contained_path(root, "slides"))
    if slides.is_symlink():
        raise ValueError("Source slides directory must not be a symlink")
    timeline_path = source_path(slides, "timestamps.json")
    ocr_path = source_path(root, "slides_raw.json")
    timeline_bytes, ocr_bytes = timeline_path.read_bytes(), ocr_path.read_bytes()
    timeline, raw = json.loads(timeline_bytes), json.loads(ocr_bytes)
    if not isinstance(timeline, list) or not isinstance(raw, list):
        raise ValueError("Expected arrays in timestamps.json and slides_raw.json")
    if len(raw) != len(timeline) or not timeline:
        raise ValueError("Empty or mismatched timeline/OCR; run extract_slides and quick_ocr")
    names = set()
    for i, (s, o) in enumerate(zip(timeline, raw), 1):
        name = safe_basename(s["filename"], "frame filename")
        if not re.fullmatch(r"frame_\d+\.jpg", name) or name in names:
            raise ValueError(f"Invalid or duplicate frame filename at slide {i}")
        names.add(name)
        first, end = s.get("first_ts", s["timestamp"]), s["timestamp"]
        if (s["slide"] != i or o["slide_id"] != i or o["filename"] != name
                or o["timestamp_start"] != first or o["timestamp_end"] != end
                or not math.isfinite(first) or not math.isfinite(end)
                or not 0 <= first <= end):
            raise ValueError(f"Timeline/OCR mismatch at slide {i}")
        source_path(slides, name)
    return slides, timeline, raw, {
        "slides/timestamps.json": sha(timeline_bytes),
        "slides_raw.json": sha(ocr_bytes),
    }


def check_tesseract(languages: str) -> str:
    if not shutil.which("tesseract"):
        raise ValueError("Tesseract executable is missing")
    available = subprocess.check_output(["tesseract", "--list-langs"], text=True).splitlines()
    missing = set(languages.split("+")) - set(available)
    if missing:
        raise ValueError(f"Missing Tesseract language packs: {sorted(missing)}")
    return subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0]


def crop_ocr(path: Path, languages: str, psm: int, threads: int):
    text, confidence, items, error = tesseract_text_ex(str(path), languages, psm, threads)
    if error is not None:
        raise RuntimeError(f"Crop OCR failed for {path.name}: {error}")
    with Image.open(path) as im:
        w, h = im.size
    return {
        "quick_text": text, "quick_title_guess": derive_title_guess(items, h),
        "ocr_text_density": round(derive_density(items, w, h), 3),
        "parse_valid": True, "ocr_error": None,
        "model_confidence": round(confidence, 3),
    }, {
        "file_size_kb": file_size_kb(path),
        "laplacian_variance": laplacian_variance(str(path)),
        "quick_text_len": len(text),
    }


def no_crop_ocr():
    return {
        "quick_text": "", "quick_title_guess": "", "ocr_text_density": 0.0,
        "parse_valid": False, "ocr_error": "roi_not_proposed", "model_confidence": 0.0,
    }, {"file_size_kb": 0.0, "laplacian_variance": 0.0, "quick_text_len": 0}


def run(root: Path, roi_dir: str = "slide_roi", languages: str = "pol+eng",
        psm: int = 11, threads: int = 4) -> dict:
    root = root.resolve(strict=True)
    name = safe_basename(roi_dir, "ROI output directory")
    dest = root / name
    if threads < 1:
        raise ValueError("OCR thread count must be positive")
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"{name} already exists; choose a fresh --roi-dir")
    slides, timeline, raw, source_hashes = read_inputs(root)
    version = check_tesseract(languages)

    # Final artifacts are staged on the destination filesystem for one rename;
    # all analysis/label OCR is in memory. Refuse concurrent publishers.
    lock = root / f".{name}.lock"
    lock.mkdir(mode=0o700)
    try:
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"{name} already exists; choose a fresh --roi-dir")
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as temp:
            stage = Path(temp)
            (stage / "slides").mkdir()
            reports, cropped_timeline, cropped_ocr = [], [], []
            for s, o in zip(timeline, raw):
                i, filename = s["slide"], s["filename"]
                source_rel = f"slides/{filename}"
                # Hash exactly the bytes used for geometry.
                data = source_path(slides, filename).read_bytes()
                source_hashes[source_rel] = sha(data)
                with Image.open(io.BytesIO(data)) as original:
                    image = original.convert("RGB")
                w, h = image.size
                full_ocr = o.get("ocr", {})
                full_text = full_ocr.get("quick_text", "") if full_ocr.get("parse_valid") else ""
                p = propose(image, full_text,
                            lambda im, box: read_banner(im, box, languages, threads))
                crop = p.crop_box
                out_file = stage / "slides" / filename
                if crop:
                    image.crop(crop).save(out_file, quality=95, subsampling=0)
                    ocr, entropy = crop_ocr(out_file, languages, psm, threads)
                else:
                    ocr, entropy = no_crop_ocr()
                first, end = s.get("first_ts", s["timestamp"]), s["timestamp"]
                state = {"roi_status": p.status, "review_required": True, "export_eligible": False}
                reports.append({
                    "slide_id": i, "filename": filename, "source": source_rel,
                    "timestamp_start": first, "timestamp_end": end,
                    "source_size": [w, h], "status": p.status, "reason": p.reason,
                    "banner_box": p.banner, "presentation_box": p.presentation_box,
                    "shared_area_box": p.shared_area_box,
                    "crop_box": crop,
                    "normalized_crop_box": [crop[0]/w, crop[1]/h, crop[2]/w, crop[3]/h] if crop else None,
                    "top_trim_px": crop[1]-p.presentation_box[1] if crop else None,
                    "crop_file": f"slides/{filename}" if crop else None,
                    "crop_sha256": sha(out_file.read_bytes()) if crop else None,
                    "crop_ocr_valid": ocr["parse_valid"],
                    "review_required": True, "export_eligible": False,
                })
                cropped_timeline.append(dict(s, **state))
                cropped_ocr.append({
                    "slide_id": i, "pipeline_stage": "raw", "filename": filename,
                    "timestamp_start": first, "timestamp_end": end,
                    "time_str": f"{fmt_hms(first)}-{fmt_hms(end)}", "missing_frame": not bool(crop),
                    "ocr": ocr, "entropy": entropy, **state,
                })
                print(f"[zoom_roi] slide {i}: {p.status} ({p.reason})", flush=True)

            # Do not publish a result against inputs modified during analysis.
            for rel, expected in source_hashes.items():
                if sha(Path(contained_path(root, rel)).read_bytes()) != expected:
                    raise RuntimeError(f"Source changed during ROI analysis: {rel}")
            n_crops = sum(r["crop_file"] is not None for r in reports)
            write_json(stage / "slides" / "timestamps.json", cropped_timeline)
            write_json(stage / "slides_raw.json", cropped_ocr)
            report = {
                "schema": 1, "profile": "zoom_browser_share_v2",
                "state": "review_required" if n_crops else "no_crop_candidates",
                "complete": True, "coordinate_convention": "half-open LTRB pixels",
                "representative_frames_only": True, "auto_export": False,
                "settings": {"languages": languages, "psm": psm, "ocr_threads": threads,
                             "tesseract_version": version},
                "source_sha256": source_hashes,
                "output_sha256": {
                    "slides/timestamps.json": sha((stage / "slides/timestamps.json").read_bytes()),
                    "slides_raw.json": sha((stage / "slides_raw.json").read_bytes()),
                },
                "n_source_frames": len(reports), "n_crops": n_crops,
                "n_unknown": len(reports)-n_crops, "frames": reports,
            }
            write_json(stage / "roi_report.json", report)
            if dest.exists() or dest.is_symlink():
                raise RuntimeError(f"{name} appeared during analysis")
            os.rename(stage, dest)
    finally:
        lock.rmdir()
    print(f"[zoom_roi] {report['n_crops']}/{report['n_source_frames']} crop proposals; "
          f"{report['n_unknown']} unknown. Review required: {dest}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--roi-dir", default="slide_roi", help="Fresh subdirectory of OUT")
    parser.add_argument("--languages", default="pol+eng")
    parser.add_argument("--psm", type=int, default=11, choices=range(3, 14))
    parser.add_argument("--ocr-threads", type=int, default=4)
    args = parser.parse_args()
    try:
        run(args.out_dir, args.roi_dir, args.languages, args.psm, args.ocr_threads)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
