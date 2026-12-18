"""Prepare a human-review queue and a private NAS review bundle.

ROI candidates remain unapproved. The crop-only archive omits full-frame
evidence; the explicitly private NAS archive retains both representations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

FRAME = re.compile(r"frame_\d+\.jpg")
AUDIT_FILES = ("manifest.json", "transcript_old.json", "transcript_old.txt",
               "transcript.diff", "transcript_review.json")
REVIEW_HEADER = ["filename", "status", "comment"]


def file_at(root: Path, rel: str) -> Path:
    p = root / rel
    # Reject symlinks, including symlinked parent directories.
    if not p.is_file() or p.resolve() != p.absolute():
        raise ValueError(f"Missing or unsafe file: {rel}")
    return p


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(root: Path, rel: str):
    return json.loads(file_at(root, rel).read_text(encoding="utf-8"))


def slide_files(root: Path, roi_mode: str) -> tuple[Path, list[str]]:
    """Validate the representative-frame set, including an existing ROI run."""
    root = root.resolve(strict=True)
    source = read_json(root, "slides/timestamps.json")
    if not isinstance(source, list):
        raise ValueError("Invalid source timeline")
    source_names = [r["filename"] for r in source]
    if len(set(source_names)) != len(source_names) or not all(
            isinstance(n, str) and FRAME.fullmatch(n) for n in source_names):
        raise ValueError("Unexpected or duplicate source frame names")
    if roi_mode == "off":
        raw = read_json(root, "slides_raw.json")
        if [r["filename"] for r in raw] != source_names:
            raise ValueError("Full-frame OCR does not match the source timeline")
        for name in source_names:
            file_at(root, "slides/" + name)
        return root, source_names

    roi = root / "slide_roi"
    report = read_json(root, "slide_roi/roi_report.json")
    if report.get("schema") != 1 or report.get("complete") is not True:
        raise ValueError("Incomplete or unsupported ROI report")
    # Check exact source and cropped-JSON hashes before reusing/publishing.
    expected = {"slides/timestamps.json", "slides_raw.json",
                *("slides/" + n for n in source_names)}
    hashes = report["source_sha256"]
    if set(hashes) != expected or any(sha(file_at(root, k)) != v for k, v in hashes.items()):
        raise ValueError("ROI source hashes no longer match; inspect or move the stale ROI directory")
    hashes = report["output_sha256"]
    if set(hashes) != {"slides/timestamps.json", "slides_raw.json"} or any(
            sha(file_at(roi, k)) != v for k, v in hashes.items()):
        raise ValueError("ROI metadata hashes no longer match")
    timeline = read_json(roi, "slides/timestamps.json")
    raw = read_json(roi, "slides_raw.json")
    frames = report["frames"]
    if any([r["filename"] for r in rows] != source_names for rows in (timeline, raw, frames)):
        raise ValueError("ROI frame IDs do not match the source timeline")
    names = []
    for frame, ocr in zip(frames, raw):
        name = frame["filename"]
        crop = frame["crop_file"]
        if crop is None:
            if not ocr["missing_frame"]:
                raise ValueError(f"Expected missing-frame placeholder: {name}")
            continue
        if crop != "slides/" + name or sha(file_at(roi, crop)) != frame["crop_sha256"]:
            raise ValueError(f"ROI crop hash mismatch: {name}")
        if ocr["missing_frame"] or frame["export_eligible"] is not False:
            raise ValueError(f"Inconsistent ROI proposal: {name}")
        names.append(name)
    if (report["n_source_frames"], report["n_crops"], report["n_unknown"]) != (
            len(source_names), len(names), len(source_names) - len(names)):
        raise ValueError("ROI counts do not match manifest")
    return roi, names


def check_review(path: Path, names: list[str]) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe review.tsv")
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        if next(reader, None) != REVIEW_HEADER:
            raise ValueError("review.tsv has an unexpected header")
        rows = list(reader)
    if any(len(r) not in (2, 3) for r in rows) or sorted(r[0] for r in rows) != sorted(names):
        raise ValueError("Existing review.tsv does not match the current images; preserve it and resolve manually")


def prepare_review(root: Path, roi_mode: str) -> None:
    visual, names = slide_files(root, roi_mode)
    review = visual / "slides" / "review.tsv"
    if review.exists() or review.is_symlink():
        check_review(review, names)
        print("[INFO] Preserving existing slide review")
        return
    # Do not silently overwrite an operator's decisions, even on a retry.
    fd, tmp_name = tempfile.mkstemp(prefix=".review-", suffix=".tmp", dir=review.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(REVIEW_HEADER)
            writer.writerows((name, "pending", "") for name in names)
        os.link(tmp, review)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"[INFO] {len(names)} slide images awaiting review")
    if not names:
        print("[WARN] No slide candidates; timeline retained for manual recovery")


def visual_members(root: Path, roi_mode: str, prefix: str = "",
                   require_review: bool = True):
    visual, names = slide_files(root, roi_mode)
    review = visual / "slides" / "review.tsv"
    members = [(file_at(visual, name), prefix + name) for name in (
        "slides/timestamps.json", "slides_raw.json")]
    if require_review or review.exists() or review.is_symlink():
        check_review(review, names)
        members.append((file_at(visual, "slides/review.tsv"), prefix + "slides/review.tsv"))
    members.extend((file_at(visual, "slides/" + name), prefix + "slides/" + name)
                   for name in names)
    if roi_mode == "zoom":
        members.append((file_at(visual, "roi_report.json"), prefix + "roi_report.json"))
    return members


def build_archive(root: Path, archive: Path, media_type: str, roi_mode: str,
                  include_source: bool = False) -> None:
    root = root.resolve(strict=True)
    files = [(file_at(root, name), name) for name in (
        "source.txt", "transcript.json", "transcript.txt", "asr_suspects.json")]
    files += [(file_at(root, "asr_audit/" + name), "asr_audit/" + name)
              for name in AUDIT_FILES]
    dirs = ["asr_audit"]
    if media_type == "video":
        dirs.append("slides")
        if roi_mode == "zoom" and include_source:
            files.extend(visual_members(root, "off", require_review=False))
            dirs.extend(("slide_roi", "slide_roi/slides"))
            files.extend(visual_members(root, "zoom", prefix="slide_roi/"))
        else:
            files.extend(visual_members(root, roi_mode))
    write_archive(archive, dirs, files)


def build_roi_archive(root: Path, archive: Path) -> None:
    """Archive only the validated ROI directory contents, for an existing NAS job."""
    write_archive(archive, ["slides"], visual_members(root.resolve(strict=True), "zoom"))


def write_archive(archive: Path, dirs, files) -> None:
    # Explicit allowlist: no media, logs, locks, credentials or checkpoints.
    if archive.is_symlink() or not archive.is_file() or archive.stat().st_size != 0:
        raise ValueError("Archive path must be a fresh empty regular file")
    with tarfile.open(archive, "w", format=tarfile.GNU_FORMAT) as tar:
        for name in dirs:
            entry = tarfile.TarInfo(name)
            entry.type = tarfile.DIRTYPE
            entry.mode = 0o755
            tar.addfile(entry)
        for path, name in files:
            with path.open("rb") as f:
                entry = tarfile.TarInfo(name)
                entry.size = os.fstat(f.fileno()).st_size
                entry.mtime = int(os.fstat(f.fileno()).st_mtime)
                entry.mode = 0o644
                tar.addfile(entry, f)
    print(f"[INFO] Prepared {len(files)} review-bundle files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify-roi", "review", "archive", "roi-archive"))
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--roi-mode", choices=("zoom", "off"), default="zoom")
    parser.add_argument("--media-type", choices=("audio", "video"), default="video")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--include-source", action="store_true",
                        help="Private NAS archive: retain originals and nested slide_roi")
    args = parser.parse_args()
    try:
        if args.action == "verify-roi":
            slide_files(args.out_dir, args.roi_mode)
        elif args.action == "review":
            prepare_review(args.out_dir, args.roi_mode)
        else:
            if args.archive is None:
                parser.error("--archive is required")
            if args.action == "roi-archive":
                build_roi_archive(args.out_dir, args.archive)
            else:
                build_archive(args.out_dir, args.archive, args.media_type, args.roi_mode,
                              include_source=args.include_source)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

