"""Prepare a human-review queue and a private NAS review bundle.

ROI candidates remain unapproved. Finalize the local WORK directory before
audio processing and export. The NAS receives the same review table and
original JPEGs under the -uncrop suffix, never full-frame OCR.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import subprocess
import tarfile
import tempfile
from pathlib import Path

FRAME = re.compile(r"frame_\d+\.jpg")
AUDIT_FILES = ("manifest.json", "transcript_old.json", "transcript_old.txt",
               "transcript.diff", "transcript_review.json")
REVIEW_HEADER = ["filename", "status", "comment"]
LAYOUT = "unified_v1"
FINALIZE_DIR = ".roi-finalize"
ASR_ARTIFACTS = ("source.txt", "transcript.json", "transcript.txt", "asr_suspects.json",
                 "asr_suspects.txt", *("asr_audit/" + name for name in AUDIT_FILES))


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


def is_unified(root: Path) -> bool:
    report = root / "roi_report.json"
    return report.is_file() and read_json(root, "roi_report.json").get("package_layout") == LAYOUT


def original_name(name: str) -> str:
    return "slides/" + name.removesuffix(".jpg") + "-uncrop.jpg"


def verify_unified(root: Path, require_originals: bool = True):
    """Validate a finalized visual package, including byte-identical originals."""
    report = read_json(root, "roi_report.json")
    if (report.get("package_layout") != LAYOUT or report.get("schema") != 1
            or report.get("complete") is not True):
        raise ValueError("Not a completed unified visual package")
    timeline = read_json(root, "slides/timestamps.json")
    raw = read_json(root, "slides_raw.json")
    names = [r["filename"] for r in timeline]
    if len(set(names)) != len(names) or not all(FRAME.fullmatch(n) for n in names):
        raise ValueError("Unexpected or duplicate source frame names")
    frames = report["frames"]
    if any([r["filename"] for r in rows] != names for rows in (raw, frames)):
        raise ValueError("Unified frame IDs do not match the timeline")
    hashes = report["output_sha256"]
    if set(hashes) != {"slides/timestamps.json", "slides_raw.json"} or any(
            sha(file_at(root, k)) != v for k, v in hashes.items()):
        raise ValueError("ROI metadata hashes no longer match")
    crops = []
    for frame, ocr in zip(frames, raw):
        name = frame["filename"]
        original = original_name(name)
        if require_originals:
            if (frame["original_file"] != original
                    or sha(file_at(root, original)) != report["source_sha256"]["slides/" + name]):
                raise ValueError(f"Original frame hash mismatch: {name}")
        crop = frame["crop_file"]
        if crop is None:
            if not ocr["missing_frame"] or (root / "slides" / name).exists():
                raise ValueError(f"Expected missing-frame placeholder: {name}")
        else:
            if (crop != "slides/" + name or sha(file_at(root, crop)) != frame["crop_sha256"]
                    or ocr["missing_frame"] or frame["export_eligible"] is not False):
                raise ValueError(f"ROI crop hash mismatch: {name}")
            crops.append(name)
    if (report["n_source_frames"], report["n_crops"], report["n_unknown"]) != (
            len(names), len(crops), len(names) - len(crops)):
        raise ValueError("ROI counts do not match manifest")
    check_review(file_at(root, "slides/review.tsv"), names)
    return names, crops, report


def slide_files(root: Path, roi_mode: str) -> tuple[Path, list[str]]:
    """Validate the representative-frame set, including an existing ROI run."""
    root = root.resolve(strict=True)
    if roi_mode == "zoom" and is_unified(root):
        _, crops, _ = verify_unified(root)
        return root, crops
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


def read_review(path: Path) -> dict[str, tuple[str, str]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or unsafe review.tsv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        if next(reader, None) != REVIEW_HEADER:
            raise ValueError("review.tsv has an unexpected header")
        rows = list(reader)
    if (any(len(r) not in (2, 3) or not FRAME.fullmatch(r[0]) or not r[1].strip()
            for r in rows) or len({r[0] for r in rows}) != len(rows)):
        raise ValueError(f"Invalid or duplicate review.tsv rows: {path}")
    return {r[0]: (r[1], r[2] if len(r) == 3 else "") for r in rows}


def check_review(path: Path, names: list[str]) -> None:
    if set(read_review(path)) != set(names):
        raise ValueError("Existing review.tsv does not match the current images; preserve it and resolve manually")


AUTO_DISCARD = "ROI: no crop"


def merged_review(root: Path, names: list[str], crops: list[str],
                  original_review: Path | None = None,
                  crop_review: Path | None = None):
    """Keep content classifications, prefer explicit review of the crop."""
    def optional(path, valid_sets):
        if not path.exists() and not path.is_symlink():
            return {}
        rows = read_review(path)
        if set(rows) not in valid_sets:
            raise ValueError(f"Existing review.tsv does not match the current images: {path}")
        return rows

    original = optional(original_review or root / "slides/review.tsv", [set(names)])
    cropped = optional(crop_review or root / "slide_roi/slides/review.tsv",
                       [set(names), set(crops)])
    crop_set = set(crops)
    for name in names:
        default = ("pending", "") if name in crop_set else ("discard", AUTO_DISCARD)
        old = original.get(name, ("pending", ""))
        new = cropped.get(name, ("pending", ""))
        old_explicit = old not in (("pending", ""), ("discard", AUTO_DISCARD))
        new_explicit = new not in (("pending", ""), ("discard", AUTO_DISCARD))
        if old_explicit and new_explicit and old != new:
            print(f"[WARN] Different reviews for {name}; keeping crop review")
            # Retain both decisions in the unified table rather than silently
            # dropping an earlier manual comment.
            if old[1]:
                new = (new[0], (new[1] + " | " if new[1] else "") +
                       f"Original review ({old[0]}): {old[1]}")
            else:
                new = (new[0], (new[1] + " | " if new[1] else "") +
                       f"Original review: {old[0]}")
        decision = new if new_explicit else old if old_explicit else default
        if name not in crop_set and decision[0].lower() in ("keep", "accepted"):
            print(f"[WARN] {name} has a manual keep decision but no ROI image; manual crop needed")
        yield (name, *decision)


def write_review(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(REVIEW_HEADER)
        writer.writerows(rows)


def prepare_review(root: Path, roi_mode: str) -> None:
    if roi_mode == "zoom" and is_unified(root):
        verify_unified(root.resolve())
        print("[INFO] Preserving unified slide review")
        return
    visual, names = slide_files(root, roi_mode)
    review = visual / "slides" / "review.tsv"
    all_names = [r["filename"] for r in read_json(root.resolve(), "slides/timestamps.json")]
    if review.exists() or review.is_symlink():
        if set(read_review(review)) not in ([set(names), set(all_names)] if roi_mode == "zoom" else [set(names)]):
            raise ValueError("Existing review.tsv does not match the current images; preserve it and resolve manually")
        print("[INFO] Preserving existing slide review")
        return
    # Do not silently overwrite an operator's decisions, even on a retry.
    fd, tmp_name = tempfile.mkstemp(prefix=".review-", suffix=".tmp", dir=review.parent)
    tmp = Path(tmp_name)
    try:
        os.close(fd)
        rows = merged_review(root.resolve(), all_names, names) if roi_mode == "zoom" else (
            (name, "pending", "") for name in names)
        write_review(tmp, rows)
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


def unified_members(root: Path, scratch: Path, include_source: bool,
                    original_review: Path | None = None, crop_review: Path | None = None):
    if is_unified(root):
        names, crops, report = verify_unified(root)
        files = [(file_at(root, name), name) for name in
                 ("slides/timestamps.json", "slides_raw.json", "slides/review.tsv")]
        files += [(file_at(root, "slides/" + name), "slides/" + name) for name in crops]
        if include_source:
            files.append((file_at(root, "roi_report.json"), "roi_report.json"))
            files += [(file_at(root, original_name(name)), original_name(name)) for name in names]
        else:
            report["original_jpegs_included"] = False
            for frame in report["frames"]:
                frame["original_file"] = frame["source"] = None
            report_path = scratch / "roi_report.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            files.append((report_path, "roi_report.json"))
        if original_review is not None or crop_review is not None:
            raise ValueError("Review overrides are only supported on legacy split packages")
        return files
    roi, crops = slide_files(root, "zoom")
    _, names = slide_files(root, "off")
    report = read_json(roi, "roi_report.json")
    report["package_layout"] = LAYOUT
    report["source_hash_scope"] = "pre-crop layout; original JPEG hashes map to -uncrop names"
    report["original_jpegs_included"] = include_source
    for frame in report["frames"]:
        name = frame["filename"]
        frame["source_work_file"] = frame.get("source", "slides/" + name)
        frame["original_file"] = original_name(name) if include_source else None
        frame["source"] = frame["original_file"]
    report_path = scratch / "roi_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_path = scratch / "review.tsv"
    write_review(review_path, merged_review(root, names, crops, original_review, crop_review))
    files = [(file_at(roi, name), name) for name in ("slides/timestamps.json", "slides_raw.json")]
    files += [(review_path, "slides/review.tsv"), (report_path, "roi_report.json")]
    files += [(file_at(roi, "slides/" + name), "slides/" + name) for name in crops]
    if include_source:
        files += [(file_at(root, "slides/" + name), original_name(name))
                  for name in names]
    return files


def _check_exact_visual_directory(path: Path, names: list[str], allow_review=True):
    expected = {"timestamps.json", *names}
    if allow_review and (path / "review.tsv").exists():
        expected.add("review.tsv")
    if path.is_symlink() or set(p.name for p in path.iterdir()) != expected:
        raise ValueError(f"Unexpected files in {path}; move extras aside before finalizing")


def finalize_layout(root: Path) -> None:
    """Replace the legacy local visual layout with a recoverable unified one.

    Prepare all files before modifying WORK. If interrupted after the journal
    is published, retry rolls forward the individual renames. No ASR artifact
    or stage marker is moved; old full-frame OCR is removed only after validation.
    """
    root = root.resolve(strict=True)
    journal = root / FINALIZE_DIR
    # Separate from the runner's .lock, which it already holds.
    with (root / ".roi-layout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if journal.is_symlink():
            raise ValueError("Unsafe ROI finalization journal")
        if not journal.exists():
            if is_unified(root):
                verify_unified(root)
                print("[INFO] WORK visual layout already finalized")
                return
            if (root / "roi_report.json").exists():
                raise ValueError("Existing root ROI report conflicts with finalization")
            roi, crops = slide_files(root, "zoom")
            _, names = slide_files(root, "off")
            _check_exact_visual_directory(root / "slides", names)
            _check_exact_visual_directory(roi / "slides", crops)
            if set(p.name for p in roi.iterdir()) != {"slides", "slides_raw.json", "roi_report.json"}:
                raise ValueError("Unexpected files in legacy ROI directory; move extras aside")
            with tempfile.TemporaryDirectory(prefix=".roi-stage-", dir=root) as temp:
                stage = Path(temp)
                new = stage / "new"
                new.mkdir()
                (stage / "backup").mkdir()
                files = unified_members(root, stage, True)
                for source, rel in files:
                    target = new / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Preserve image bytes without copying all JPEG data.
                    os.link(source, target)
                verify_unified(new)
                # The staged report/review have hardlinks under new/ now.
                (stage / "roi_report.json").unlink()
                (stage / "review.tsv").unlink()
                os.rename(stage, journal)

        # Each component has exactly one staged replacement. A missing staged
        # component means its rename already succeeded; the final manifest
        # verifies the complete layout before the backup is removed.
        new, backup = journal / "new", journal / "backup"
        for name in ("slides", "slides_raw.json", "roi_report.json"):
            staged, target, old = new / name, root / name, backup / name
            if staged.exists():
                if target.exists():
                    if old.exists():
                        raise ValueError(f"Ambiguous ROI recovery for {name}")
                    os.rename(target, old)
                os.rename(staged, target)
        verify_unified(root)
        old_roi = root / "slide_roi"
        if old_roi.exists():
            os.rename(old_roi, backup / "slide_roi")
        shutil.rmtree(journal)
        print(f"[INFO] Unified WORK visual layout: {root}")


def recrop_directory(root: Path, destination: Path, languages: str, psm: int, threads: int):
    """Build a fresh visual revision from local originals, without raw media."""
    root = root.resolve(strict=True)
    names, _, previous_report = verify_unified(root)
    destination = fresh_destination(root, destination)
    with tempfile.TemporaryDirectory(prefix=".recrop-", dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        (stage / "slides").mkdir()
        for name in names:
            shutil.copyfile(file_at(root, original_name(name)), stage / "slides" / name)
        timeline = read_json(root, "slides/timestamps.json")
        for row in timeline:
            for field in ("roi_status", "review_required", "export_eligible"):
                row.pop(field, None)
        (stage / "slides/timestamps.json").write_text(json.dumps(timeline, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
        shutil.copyfile(file_at(root, "slides/review.tsv"), stage / "slides/review.tsv")
        scripts = Path(__file__).resolve().parent
        subprocess.run([sys.executable, str(scripts / "quick_ocr.py"), str(stage),
                        "--backend", "tesseract", "--languages", languages,
                        "--psm", str(psm), "--ocr-threads", str(threads)], check=True)
        subprocess.run([sys.executable, str(scripts / "crop_zoom_slides.py"), str(stage),
                        "--languages", languages, "--psm", str(psm),
                        "--ocr-threads", str(threads)], check=True)
        finalize_layout(stage)
        # An explicit acceptance applies to the old image, not a newly changed
        # crop. Preserve the earlier decision in the comment and queue it again.
        _, _, next_report = verify_unified(stage)
        previous = {f["filename"]: f["crop_sha256"] for f in previous_report["frames"]}
        review = stage / "slides/review.tsv"
        rows = read_review(review)
        for frame in next_report["frames"]:
            name = frame["filename"]
            old_status, comment = rows[name]
            if old_status.lower() in ("keep", "accepted") and previous[name] != frame["crop_sha256"]:
                rows[name] = ("pending" if frame["crop_file"] else "discard",
                              f"Previous review: {old_status}; crop changed" +
                              (f" | {comment}" if comment else ""))
        write_review(review, ((name, *rows[name]) for name in names))
        for rel in ASR_ARTIFACTS:
            if (root / rel).exists():
                target = stage / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file_at(root, rel), target)
        if destination.exists() or destination.is_symlink():
            raise ValueError("Destination appeared during recrop")
        os.rename(stage, destination)
    print(f"[INFO] Recropped WORK package: {destination}")


def fresh_destination(root: Path, destination: Path) -> Path:
    if destination.is_symlink():
        raise ValueError("Choose a fresh destination outside the original package")
    destination = destination.resolve(strict=False)
    if destination.exists() or root in destination.parents:
        raise ValueError("Choose a fresh destination outside the original package")
    return destination


def build_archive(root: Path, archive: Path, media_type: str, roi_mode: str,
                  include_source: bool = False, original_review: Path | None = None,
                  crop_review: Path | None = None) -> None:
    root = root.resolve(strict=True)
    files = [(file_at(root, name), name) for name in (
        "source.txt", "transcript.json", "transcript.txt", "asr_suspects.json")]
    files += [(file_at(root, "asr_audit/" + name), "asr_audit/" + name)
              for name in AUDIT_FILES]
    dirs = ["asr_audit"]
    with tempfile.TemporaryDirectory(prefix=".review-", dir=archive.parent) as temp:
        if media_type == "video":
            dirs.append("slides")
            if roi_mode == "zoom":
                files.extend(unified_members(root, Path(temp), include_source,
                                             original_review, crop_review))
            else:
                files.extend(visual_members(root, roi_mode))
        write_archive(archive, dirs, files)


def visual_publication(root: Path, roi_mode: str):
    """Describe immutable visual artifacts, excluding human-editable review."""
    root = root.resolve(strict=True)
    if roi_mode == "zoom":
        if not is_unified(root):
            raise ValueError("Finalize WORK before publishing slides")
        # No temporary report is necessary for an already unified package.
        files = unified_members(root, root, True)
    else:
        files = visual_members(root, "off")
    files.insert(0, (file_at(root, "source.txt"), "source.txt"))
    manifest = {"schema": 1, "kind": "slides-ready", "sha256": {
        name: sha(path) for path, name in files if name != "slides/review.tsv"}}
    return files, json.dumps(manifest, sort_keys=True, indent=2) + "\n"


def build_visual_archive(root: Path, archive: Path, roi_mode: str):
    files, manifest = visual_publication(root, roi_mode)
    with tempfile.TemporaryDirectory(prefix=".visual-", dir=archive.parent) as temp:
        marker = Path(temp) / "slides-ready.json"
        marker.write_text(manifest, encoding="utf-8")
        write_archive(archive, ["slides"], files + [(marker, marker.name)])


def build_asr_archive(root: Path, archive: Path):
    root = root.resolve(strict=True)
    names = ("transcript.json", "transcript.txt", "asr_suspects.json",
             *("asr_audit/" + name for name in AUDIT_FILES))
    write_archive(archive, ["asr_audit"], [(file_at(root, n), n) for n in names])


def build_roi_archive(root: Path, archive: Path) -> None:
    """Archive only unified visual files, without requiring ASR artifacts."""
    with tempfile.TemporaryDirectory(prefix=".review-", dir=archive.parent) as temp:
        write_archive(archive, ["slides"], unified_members(root.resolve(strict=True), Path(temp), True))


def unify_directory(root: Path, destination: Path) -> None:
    """Convert an older dual-view package into a new sibling, never in place."""
    root = root.resolve(strict=True)
    destination = fresh_destination(root, destination)
    # Keep authoritative existing ASR files as-is; older packages may not
    # contain an audit. Never infer or manufacture missing artifacts.
    extras = ASR_ARTIFACTS
    with tempfile.TemporaryDirectory(prefix=".unify-", dir=destination.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        files = unified_members(root, Path(temp), True)
        files += [(file_at(root, name), name) for name in extras if (root / name).exists()]
        for path, name in files:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        if destination.exists() or destination.is_symlink():
            raise ValueError("Destination appeared during migration")
        os.rename(stage, destination)
    print(f"[INFO] Unified review package: {destination}")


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
    parser.add_argument("action", choices=("verify-roi", "review", "archive", "roi-archive", "unify", "finalize", "recrop", "visual-archive", "visual-manifest", "asr-archive"))
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--roi-mode", choices=("zoom", "off"), default="zoom")
    parser.add_argument("--media-type", choices=("audio", "video"), default="video")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--include-source", action="store_true",
                        help="Private NAS archive: retain -uncrop.jpg originals")
    parser.add_argument("--destination", type=Path, help="Fresh unified package directory")
    parser.add_argument("--languages", default="pol+eng")
    parser.add_argument("--psm", type=int, default=11, choices=range(3, 14))
    parser.add_argument("--ocr-threads", type=int, default=4)
    parser.add_argument("--original-review", type=Path, help="Authoritative original review override")
    parser.add_argument("--crop-review", type=Path, help="Authoritative crop review override")
    args = parser.parse_args()
    try:
        if args.action == "verify-roi":
            slide_files(args.out_dir, args.roi_mode)
        elif args.action == "review":
            prepare_review(args.out_dir, args.roi_mode)
        elif args.action == "finalize":
            finalize_layout(args.out_dir)
        elif args.action == "recrop":
            if args.destination is None:
                parser.error("--destination is required")
            recrop_directory(args.out_dir, args.destination, args.languages, args.psm, args.ocr_threads)
        elif args.action == "visual-manifest":
            print(visual_publication(args.out_dir, args.roi_mode)[1], end="")
        elif args.action == "unify":
            if args.destination is None:
                parser.error("--destination is required")
            unify_directory(args.out_dir, args.destination)
        else:
            if args.archive is None:
                parser.error("--archive is required")
            if args.action == "visual-archive":
                build_visual_archive(args.out_dir, args.archive, args.roi_mode)
            elif args.action == "asr-archive":
                build_asr_archive(args.out_dir, args.archive)
            elif args.action == "roi-archive":
                build_roi_archive(args.out_dir, args.archive)
            else:
                build_archive(args.out_dir, args.archive, args.media_type, args.roi_mode,
                              include_source=args.include_source, original_review=args.original_review,
                              crop_review=args.crop_review)
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

