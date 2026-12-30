"""Run only OCR on a preselected photo folder in an existing NAS audio job."""
from __future__ import annotations

import argparse
import csv
from datetime import date, time
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

from _common import contained_path, die_on_unsafe_path, safe_basename
from media_capture_index import parse_filename_capture
import ocr_photos
from lecture_export import REVIEW_HEADER, write_review

# Samba's ls format is shared with process-lecture.sh: filename, DOS flags,
# size, modification time. The greedy name group supports spaces in Dropbox
# filenames. Never parse timestamps from the listing itself.
SMB_ENTRY = re.compile(r"^\s+(.+\S)\s+([A-Z]+)\s+\d+\s+")
OUTPUTS = ("photos_ocr.json", "photos_ocr.txt")
AUDIO_EXTS = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".flac", ".wma", ".opus"}


def component(name):
    safe_basename(name, what="SMB path component")
    if any(c in name for c in '"*?;'):
        raise ValueError(f"Unsafe SMB path component: {name!r}")
    return name


def smb_quote(value):
    # The command is passed as one literal argument, not through a shell.
    # smbclient itself uses quotes and semicolons to parse command strings.
    if any(c in str(value) for c in '"\r\n;'):
        raise ValueError("Unsafe SMB command argument")
    return f'"{value}"'


class Nas:
    def __init__(self, share, auth, directory):
        self.base = ["smbclient", share, "-A", str(auth)]
        self.directory = directory

    def command(self, *args, subdir=None, quiet=False):
        directory = self.directory + ("\\" + component(subdir) if subdir else "")
        env = dict(os.environ, LC_ALL="C")
        cmd = " ".join([args[0], *(smb_quote(a) for a in args[1:])])
        p = subprocess.run([*self.base, "-D", directory, "-c", cmd],
                           env=env, text=True, capture_output=True)
        if p.returncode:
            if quiet:
                return None
            raise RuntimeError(f"SMB {args[0]} failed: {p.stderr.strip() or p.stdout.strip()}")
        return p.stdout

    def listing(self, subdir=None):
        output = self.command("ls", subdir=subdir)
        entries = {}
        for line in output.splitlines():
            match = SMB_ENTRY.match(line)
            if match:
                name, attrs = match.groups()
                # Samba also lists . and ..; neither is an input.
                if name not in (".", ".."):
                    entries[name] = "D" in attrs
        return entries

    def get(self, name, path, subdir=None):
        self.command("get", component(name), path, subdir=subdir)
        if not path.is_file():
            raise RuntimeError(f"SMB get did not produce {name}")


def image_names(entries):
    return sorted(component(name) for name, directory in entries.items()
                  if not directory and Path(name).suffix.lower() in ocr_photos.IMAGE_EXTS)


def photo_location(nas, root_entries):
    """Support the job root or a single conventional photo/slide folder."""
    locations = []
    for subdir in (None, "photos", "slides"):
        if subdir is not None and not root_entries.get(subdir):
            continue
        names = image_names(root_entries if subdir is None else nas.listing(subdir))
        if names:
            locations.append((subdir, names))
    if not locations:
        raise ValueError("No photos found in the job root, photos/ or slides/")
    if len(locations) > 1:
        raise ValueError("Photos exist in multiple locations; keep the selected set in one folder")
    return locations[0]


def start_clock(value):
    if not re.fullmatch(r"\d{2}[:.]\d{2}(?:[:.]\d{2})?", value):
        raise argparse.ArgumentTypeError("Start time must be HH:MM[:SS]")
    value = value.replace(".", ":")
    try:
        time.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid 24-hour start time") from exc
    return value


def resolve_recording_start(job, clock, names):
    if not clock:
        return None
    match = re.match(r"^(\d{4}-\d{2}-\d{2})(?:\s|$)", job)
    if match:
        try:
            return f"{date.fromisoformat(match.group(1)).isoformat()}T{clock}"
        except ValueError:
            pass
    # Unknown job ID: the date can only be inferred if the capture filenames
    # agree. Do not guess which day to use for a multi-day photo set.
    dates = {dt.date() for name in names
             if (dt := parse_filename_capture(Path(name).stem)[0]) is not None}
    if len(dates) == 1:
        return f"{dates.pop().isoformat()}T{clock}"
    print("WARN: recording date is unknown or ambiguous; OCR without relative timestamps",
          file=sys.stderr)
    return None


def verified_duration(work, nas, root_entries, scratch):
    """Use a completed local ASR manifest only if it matches the NAS transcript."""
    manifest = work / "asr_chunks.json"
    if not manifest.is_file() or "transcript.json" not in root_entries:
        return None
    remote = scratch / "remote-transcript.json"
    try:
        nas.get("transcript.json", remote)
        info = json.loads(manifest.read_text(encoding="utf-8"))
        digest = hashlib.sha256(remote.read_bytes()).hexdigest()
        duration = float(info["duration"])
        if (info["status"] == "complete" and info["transcript_sha256"] == digest
                and math.isfinite(duration) and duration > 0):
            return duration
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        pass
    print("WARN: no matching completed ASR duration; relative offsets are unbounded",
          file=sys.stderr)
    return None


def publish(nas, generated, files=OUTPUTS, subdir=None, expected_review=None):
    """Stage artifacts before replacing them; check a review snapshot if supplied."""
    def command(*args, **kwargs):
        return nas.command(*args, subdir=subdir, **kwargs)
    token = uuid.uuid4().hex
    stages = {name: f".photos-ocr-{token}-{name}.upload" for name in files}
    backups = {name: f".photos-ocr-{token}-{name}.backup" for name in files}
    uploaded, backed_up, installed = [], [], []
    try:
        for name in files:
            # Track even a partially uploaded file for cleanup.
            uploaded.append(name)
            command("put", generated / name, stages[name])
            command("setmode", stages[name], "-s")
        entries = nas.listing(subdir)
        if "review.tsv" in files:
            if "review.tsv" in entries:
                with tempfile.TemporaryDirectory() as check_dir:
                    check = Path(check_dir) / "review.tsv"
                    nas.get("review.tsv", check, subdir)
                    if expected_review is None or check.read_bytes() != expected_review:
                        raise ValueError("NAS review.tsv changed during OCR; retry without overwriting it")
            elif expected_review is not None:
                raise ValueError("NAS review.tsv disappeared during OCR; retry")
        if any(entries.get(name) for name in files):
            raise ValueError("An OCR output filename is occupied by a directory")
        for name in files:
            if name in entries:
                command("rename", name, backups[name])
                backed_up.append(name)
            command("rename", stages[name], name)
            installed.append(name)
    except Exception:
        # A failed upload must not destroy previous OCR. Never touch any
        # recording, transcript or selected image. Review changes are checked against the snapshot.
        for name in reversed(installed):
            command("del", name, quiet=True)
        for name in reversed(backed_up):
            if command("rename", backups[name], name, quiet=True) is None:
                print(f"WARN: previous {name} retained as {backups[name]}", file=sys.stderr)
        raise
    else:
        for name in backed_up:
            if command("del", backups[name], quiet=True) is None:
                print(f"WARN: old OCR retained as {backups[name]}", file=sys.stderr)
    finally:
        for name in uploaded:
            if name not in installed:
                command("del", stages[name], quiet=True)


def prepare_review(nas, subdir, names, generated):
    """Keep human decisions; only append rows for newly selected photographs."""
    previous = None
    review = generated / "review.tsv"
    if "review.tsv" in nas.listing(subdir):
        nas.get("review.tsv", review, subdir)
        previous = review.read_bytes()
        with review.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            if next(reader, None) != REVIEW_HEADER:
                raise ValueError("Existing review.tsv has an unexpected header")
            rows = list(reader)
        if (any(len(row) not in (2, 3) or not row[1].strip() for row in rows)
                or len({row[0] for row in rows}) != len(rows)):
            raise ValueError("Invalid or duplicate existing review.tsv rows")
        seen = {row[0] for row in rows}
        missing = seen - set(names)
        if missing:
            print(f"WARN: preserving {len(missing)} review row(s) for absent photos", file=sys.stderr)
        new = [name for name in names if name not in seen]
        if not new:
            return previous, False  # preserve exact bytes and do not write NAS
        rows.extend((name, "keep", "") for name in new)
    else:
        rows = [(name, "keep", "") for name in names]
    write_review(review, rows)
    return previous, True


def run(args):
    job = component(args.job)
    if not args.auth.is_file():
        raise ValueError("Missing SMB authentication file")
    if not shutil.which("smbclient"):
        raise ValueError("smbclient is required")
    nas = Nas(args.share, args.auth, args.remote_root + "\\" + job)
    root_entries = nas.listing()
    if not any(not directory and (name in ("transcript.json", "transcript.txt")
                                  or Path(name).suffix.lower() in AUDIO_EXTS)
               for name, directory in root_entries.items()):
        raise ValueError("No audio recording or processed transcript in the existing job")
    subdir, names = photo_location(nas, root_entries)
    start = resolve_recording_start(job, args.start, names)
    print(f"[START] {job} | {len(names)} photos | start: {start or 'not available'}")
    work = contained_path(args.work, job, what="local job")
    if work.is_symlink():
        raise ValueError("Local job must not be a symlink")
    work.mkdir(parents=True, exist_ok=True)
    # Share process-lecture.sh's per-job lock, not its completed-stage markers.
    lock_path = contained_path(work, ".lock")
    if lock_path.is_symlink():
        raise ValueError("Local job lock must not be a symlink")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix=".photo-ocr-", dir=work) as temporary:
            scratch = Path(temporary)
            images = scratch / "images"
            generated = scratch / "results"
            images.mkdir()
            for name in names:
                nas.get(name, contained_path(images, name), subdir=subdir)
            params = [str(images), "-o", str(generated), "--languages", args.languages,
                      "--psm", str(args.psm), "--ocr-threads", str(args.ocr_threads),
                      "--timezone", args.timezone, "--image-subdir", subdir or "."]
            if start:
                params += ["--recording-start", start]
                duration = verified_duration(work, nas, root_entries, scratch)
                if duration:
                    params += ["--recording-duration-sec", str(duration)]
            rc = ocr_photos.main(params)
            if rc:
                # Preserve the detailed result locally; do not replace a
                # successful remote OCR set with a partial failed run.
                failed = contained_path(work, "photos_ocr_failed")
                failed.mkdir(exist_ok=True)
                for name in OUTPUTS:
                    if (generated / name).is_file():
                        shutil.copyfile(generated / name, contained_path(failed, name))
                print(f"[ERROR] OCR incomplete; diagnostic results: {failed}", file=sys.stderr)
                return rc
            # Verify output paths before external publication.
            targets = [contained_path(work, name) for name in OUTPUTS]
            if any(target.is_dir() for target in targets):
                raise ValueError("A local OCR output filename is occupied by a directory")
            photo_rows = json.loads((generated / "photos_ocr.json").read_text(encoding="utf-8"))["photos"]
            ordered_names = [row["filename"] for row in photo_rows]
            if len(ordered_names) != len(names) or set(ordered_names) != set(names):
                raise ValueError("OCR result filenames do not match selected photos")
            previous, review_changed = prepare_review(nas, subdir, ordered_names, generated)
            review_dir = contained_path(work, subdir) if subdir else work
            review_dir.mkdir(exist_ok=True)
            review_target = contained_path(review_dir, "review.tsv")
            if review_target.is_dir():
                raise ValueError("Local review.tsv is a directory")
            review_hash = contained_path(review_dir, ".photo-review.sha256")
            if review_hash.is_symlink() or review_hash.is_dir():
                raise ValueError("Unsafe local photo review hash marker")
            publish(nas, generated)
            if review_changed:
                publish(nas, generated, files=("review.tsv",), subdir=subdir,
                        expected_review=previous)
            for name, target in zip(OUTPUTS, targets):
                os.replace(generated / name, target)
            # NAS review is canonical. Refresh an unchanged local mirror,
            # while retaining possible local human edits on a conflict.
            desired = (generated / "review.tsv").read_bytes()
            local = review_target.read_bytes() if review_target.is_file() else None
            synced = review_hash.read_text(encoding="ascii").strip() if review_hash.is_file() else None
            if (local is None or local == previous or local == desired
                    or hashlib.sha256(local).hexdigest() == synced):
                os.replace(generated / "review.tsv", review_target)
                review_hash.write_text(hashlib.sha256(desired).hexdigest() + "\n", encoding="ascii")
            else:
                print(f"WARN: local review differs; kept {review_target}; NAS review is canonical",
                      file=sys.stderr)
    print(f"[SUCCESS] {args.remote_root}\\{job}: OCR published; existing media and transcripts unchanged")
    return 0


@die_on_unsafe_path
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", help="existing directory name under SMB_OUTPUT")
    ap.add_argument("start", nargs="?", type=start_clock, help="optional start time HH:MM[:SS]")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--auth", type=Path, required=True)
    ap.add_argument("--share", required=True)
    ap.add_argument("--remote-root", required=True)
    ap.add_argument("--languages", default="pol+eng")
    ap.add_argument("--psm", type=int, default=11)
    ap.add_argument("--ocr-threads", type=int, default=4)
    ap.add_argument("--timezone", default="Europe/Warsaw")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
