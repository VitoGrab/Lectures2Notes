"""Integration tests with mocked inference commands and a filesystem-backed NAS."""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MEDIA = "Lecture 2026-01-02.mkv"
DATE = "2026-01-02"

MOCK_PYTHON = r'''
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.environ["L2N_TESTS"])
from test_l2n_lecture_export import fixture, AUDIT_FILES
script = Path(sys.argv[1]).name
args = sys.argv[2:]
with open(os.environ["L2N_TRACE"], "a") as f:
    f.write(script + "\n")
if script == "lecture_export.py":
    sys.exit(subprocess.call([sys.executable, sys.argv[1], *args]))
if script == "extract_slides.py":
    root = Path(args[args.index("--output-dir")+1])
    source = (root / "source.txt").read_bytes()
    fixture(root)
    (root / "source.txt").write_bytes(source)
    (root / "slide_roi").rename(root / "mock_roi")
elif script == "crop_zoom_slides.py":
    root = Path(args[0])
    (root / "mock_roi").rename(root / "slide_roi")
elif script == "prereview_slides.py":
    root = Path(args[0])
    review = root / "slides/review.tsv"
    name = args[args.index("--output-name")+1] if "--output-name" in args else "review.auto.tsv"
    dest = review if "--apply" in args else root / "slides" / name
    dest.write_text(review.read_text().replace("pending", "keep"))
elif script == "chunked_transcribe.py":
    if Path(args[0]).suffix == ".mkv":
        root = Path(args[args.index("--output-dir")+1])
        remote = Path(os.environ["L2N_NAS"]) / "outgoing" / root.name
        assert (remote / "slides/review.tsv").is_file(), "Slides must precede ASR"
        assert not (remote / "transcript.json").exists(), "ASR must not have been published early"
    if Path(args[0]).name == os.environ.get("L2N_FAIL_ASR_MEDIA"):
        sys.exit(int(os.environ.get("L2N_FAIL_ASR_CODE", "42")))
    root = Path(args[args.index("--output-dir")+1])
    for name in ("transcript.json", "transcript.txt", "asr_suspects.json"):
        (root / name).write_text("test")
    (root / "asr_audit").mkdir(exist_ok=True)
    for name in AUDIT_FILES:
        (root / "asr_audit" / name).write_text("audit")
'''

MOCK_SMB = r'''
import os, shlex, shutil, sys, tarfile
from pathlib import Path
args = sys.argv[1:]
base = Path(os.environ["L2N_NAS"])
directory = base / args[args.index("-D")+1].replace("\\", "/")
if "-Tx" in args:
    if os.environ.get("L2N_FAIL_UPLOAD") == "1":
        sys.exit(5)
    with tarfile.open(args[args.index("-Tx")+1]) as tar:
        if os.environ.get("L2N_FAIL_ASR_UPLOAD") == "1" and "transcript.json" in tar.getnames():
            sys.exit(5)
        tar.extractall(directory)
    sys.exit(0)
cmd = shlex.split(args[args.index("-c")+1])
if cmd[0] == "get":
    shutil.copyfile(directory / cmd[1].replace("\\", "/"), cmd[2])
elif cmd[0] == "ls":
    if os.environ.get("L2N_FAIL_LIST") == "1":
        sys.exit(8)
    for entry in sorted(directory.iterdir()):
        attrs = "D" if entry.is_dir() else "A"
        print(f"  {entry.name:<30}{attrs:>7} {0:8}  Tue Dec 30 12:00:00 2026")
    print("\n                100 blocks of size 1024. 90 blocks available")
elif cmd[0] == "cd":
    sys.exit(0 if (directory / cmd[1]).is_dir() else 1)
elif cmd[0] == "mkdir":
    (directory / cmd[1]).mkdir()
elif cmd[0] == "rename":
    target = directory / cmd[2].replace("\\", "/")
    if target.exists():
        sys.exit(6)
    if os.environ.get("L2N_FAIL_ASR_RENAME") == target.name:
        sys.exit(7)
    (directory / cmd[1].replace("\\", "/")).rename(target)
elif cmd[0] == "put":
    shutil.copyfile(cmd[1], directory / cmd[2])
elif cmd[0] == "del":
    (directory / cmd[1]).unlink()
elif cmd[0] == "rmdir":
    (directory / cmd[1]).rmdir()
elif cmd[0] == "setmode":
    assert (directory / cmd[1]).is_file()
else:
    raise RuntimeError(cmd)
'''


class ProcessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "scripts").mkdir()
        shutil.copyfile(REPO / "process-lecture.sh", self.repo / "process-lecture.sh")
        shutil.copyfile(REPO / "publish-slide-roi.sh", self.repo / "publish-slide-roi.sh")
        shutil.copyfile(REPO / "prereview-slides.sh", self.repo / "prereview-slides.sh")
        shutil.copyfile(REPO / "scripts/lecture_export.py", self.repo / "scripts/lecture_export.py")
        self.base = self.root / "data"
        self.nas = self.root / "nas"
        (self.nas / "incoming").mkdir(parents=True)
        (self.nas / "outgoing").mkdir()
        (self.nas / "incoming" / MEDIA).write_bytes(b"mock media")
        auth = self.root / "auth"
        auth.touch()
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name, body in (("mock-python", MOCK_PYTHON), ("smbclient", MOCK_SMB)):
            p = bin_dir / name
            p.write_text("#!" + sys.executable + "\n" + body)
            p.chmod(0o755)
        self.trace = self.root / "trace"
        self.env = dict(os.environ, PATH=str(bin_dir)+os.pathsep+os.environ["PATH"],
                        L2N_TESTS=str(REPO / "tests"), L2N_TRACE=str(self.trace), L2N_NAS=str(self.nas),
                        PYTHONDONTWRITEBYTECODE="1")
        (self.repo / ".env").write_text("\n".join(f"{k}={shlex.quote(str(v))}" for k, v in {
            "BASE": self.base, "AUTH": auth, "SMB_SHARE": "//test/share",
            "SMB_DIR": "incoming", "SMB_OUTPUT": "outgoing",
            "PYTHON": bin_dir / "mock-python", "SCRATCH_DIR": self.root,
        }.items())+"\n")

    def run_job(self, media=MEDIA, **kwargs):
        return self.run_batch(media, **kwargs)

    def run_batch(self, *args, **kwargs):
        return subprocess.run(["bash", str(self.repo / "process-lecture.sh"), *args],
                              cwd=self.root, env=dict(self.env, **kwargs),
                              capture_output=True, text=True, timeout=30)

    def add_media(self, media):
        (self.nas / "incoming" / media).write_bytes(b"mock media")
        return media

    def test_batch_continues_after_asr_failure_and_resumes(self):
        first = MEDIA
        failing = self.add_media("Lecture 2026-01-03.mkv")
        last = self.add_media("Wykład 2026-01-04.m4a")
        run = self.run_batch(first, failing, last, L2N_FAIL_ASR_MEDIA=failing)
        self.assertEqual(run.returncode, 1, run.stdout+run.stderr)
        self.assertIn("[BATCH SUMMARY] 2 succeeded, 1 failed, 0 not run (3 total)", run.stdout)
        self.assertIn(f"  OK       {first}", run.stdout)
        self.assertIn(f"  FAILED   {failing} (exit 42)", run.stdout)
        self.assertIn(f"  OK       {last}", run.stdout)
        self.assertLess(run.stdout.index(f"[BATCH 1/3] {first}"),
                        run.stdout.index(f"[BATCH 2/3] {failing}"))
        self.assertLess(run.stdout.index(f"[BATCH 2/3] {failing}"),
                        run.stdout.index(f"[BATCH 3/3] {last}"))
        self.assertTrue((self.nas / "outgoing" / "2026-01-02").exists())
        self.assertTrue((self.nas / "outgoing" / "2026-01-04").exists())
        remote = self.nas / "outgoing" / "2026-01-03"
        self.assertTrue((remote / "slides/review.tsv").is_file())
        self.assertFalse((remote / "transcript.json").exists())
        (remote / "slides/review.tsv").write_text("human edit during ASR failure")
        self.assertTrue((self.base / "input" / failing).exists())
        status = self.base / "work" / "2026-01-03" / "status"
        self.assertIn("asr | Exit: 42", (status / "error").read_text())
        self.assertFalse((status / "asr.done").exists())
        rerun = self.run_batch(first, failing, last)
        self.assertEqual(rerun.returncode, 0, rerun.stdout+rerun.stderr)
        self.assertIn("[BATCH SUMMARY] 3 succeeded, 0 failed, 0 not run (3 total)", rerun.stdout)
        self.assertTrue((status / "completed.done").exists())
        self.assertEqual(self.trace.read_text().count("chunked_transcribe.py"), 4)
        self.assertEqual((remote / "slides/review.tsv").read_text(), "human edit during ASR failure")
        self.assertTrue((remote / "transcript.json").exists())

    def test_batch_list_accepts_windows_text_and_literal_filenames(self):
        first = self.add_media("Wykład z dermatologii 2026-01-03.m4a")
        last = self.add_media("Wykład 2026-01-04 (część 1).m4a")
        # Relative list path is resolved from the caller's working directory;
        # a Windows UTF-8 BOM, CRLF and an unterminated final line are accepted.
        filename = "lista nagrań.txt"
        (self.root / filename).write_bytes(
            ("\ufeff" + first + "\r\n\r\n  \r\n" + last).encode("utf-8"))
        run = self.run_batch("--list", filename)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertIn("[BATCH SUMMARY] 2 succeeded, 0 failed, 0 not run (2 total)", run.stdout)
        self.assertLess(run.stdout.index(first), run.stdout.index(last))
        for date, media in (("2026-01-03", first), ("2026-01-04", last)):
            self.assertEqual((self.base / "work" / date / "source.txt").read_text().strip(), media)

    def test_batch_mixed_inputs_continues_after_invalid_filename(self):
        last = self.add_media("Audio 2026-01-03.m4a")
        (self.root / "list.txt").write_text("invalid.file\n" + last + "\n")
        run = self.run_batch(MEDIA, "-l", "list.txt")
        self.assertEqual(run.returncode, 1, run.stdout+run.stderr)
        self.assertIn("[BATCH SUMMARY] 2 succeeded, 1 failed, 0 not run (3 total)", run.stdout)
        self.assertIn("  FAILED   invalid.file (exit 1)", run.stdout)
        self.assertTrue((self.base / "work" / "2026-01-03/status/completed.done").exists())

    def test_batch_invalid_list_rejected_before_starting_any_jobs(self):
        run = self.run_batch(MEDIA, "--list", "missing.txt")
        self.assertEqual(run.returncode, 2, run.stdout+run.stderr)
        self.assertFalse(self.base.exists())
        self.assertFalse(self.trace.exists())
        (self.root / "empty.txt").write_text("\n \t\n")
        self.assertEqual(self.run_batch("--list", "empty.txt").returncode, 2)

    def test_batch_single_job_preserves_failure_exit_code(self):
        run = self.run_job(L2N_FAIL_ASR_MEDIA=MEDIA)
        self.assertEqual(run.returncode, 42, run.stdout+run.stderr)
        self.assertIn(f"  FAILED   {MEDIA} (exit 42)", run.stdout)

    def test_batch_interrupted_job_does_not_start_next(self):
        last = self.add_media("Audio 2026-01-03.m4a")
        run = self.run_batch(MEDIA, last, L2N_FAIL_ASR_MEDIA=MEDIA, L2N_FAIL_ASR_CODE="130")
        self.assertEqual(run.returncode, 130, run.stdout+run.stderr)
        self.assertIn("[BATCH SUMMARY] 0 succeeded, 1 failed, 1 not run (2 total)", run.stdout)
        self.assertIn(f"  NOT RUN  {last}", run.stdout)
        self.assertFalse((self.base / "work" / "2026-01-03").exists())

    def test_video_order_and_resume(self):
        run = self.run_job(L2N_FAIL_UPLOAD="1")
        self.assertNotEqual(run.returncode, 0)
        self.assertTrue((self.base / "input" / MEDIA).exists())
        self.assertFalse((self.nas / "outgoing" / DATE).exists())
        work = self.base / "work" / DATE
        self.assertFalse((work / "slide_roi").exists())
        self.assertEqual((work / "slides/frame_0001.jpg").read_bytes(), b"crop")
        self.assertEqual((work / "slides/frame_0001-uncrop.jpg").read_bytes(), b"private screenshot")
        report = work / "slides/review.tsv"
        report.write_text("filename\tstatus\tcomment\nframe_0001.jpg\trejected\tclosing\nframe_0002.jpg\tdiscard\n")
        stages = self.trace.read_text().splitlines()
        order = ["extract_slides.py", "quick_ocr.py", "crop_zoom_slides.py", "prereview_slides.py"]
        self.assertEqual(sorted(stages.index(a) for a in order), [stages.index(a) for a in order])
        self.assertNotIn("chunked_transcribe.py", stages)
        run = self.run_job()
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertEqual(self.trace.read_text().count("chunked_transcribe.py"), 1)
        self.assertFalse((self.base / "input" / MEDIA).exists())
        remote = self.nas / "outgoing" / DATE
        self.assertEqual((remote / "slides/frame_0001-uncrop.jpg").read_bytes(), b"private screenshot")
        self.assertEqual((remote / "slides/frame_0002-uncrop.jpg").read_bytes(), b"private screenshot")
        self.assertEqual((remote / "slides/frame_0001.jpg").read_bytes(), b"crop")
        self.assertIn("rejected", (remote / "slides/review.tsv").read_text())
        self.assertEqual(report.read_bytes(), (remote / "slides/review.tsv").read_bytes())
        self.assertEqual((work / "slides_raw.json").read_bytes(), (remote / "slides_raw.json").read_bytes())
        self.assertFalse((remote / "slide_roi").exists())
        self.assertFalse((remote / "slides/frame_0002.jpg").exists())
        self.assertTrue((self.base / "work" / DATE / "status/completed.done").exists())
        # Completed jobs must not overwrite review changes on the server.
        (remote / "slides/review.tsv").write_text("human edit")
        self.assertEqual(self.run_job().returncode, 0)
        self.assertEqual((remote / "slides/review.tsv").read_text(), "human edit")

    def test_partial_asr_publication_retry_preserves_remote_review(self):
        run = self.run_job(L2N_FAIL_ASR_RENAME="transcript.txt")
        self.assertNotEqual(run.returncode, 0, run.stdout+run.stderr)
        remote = self.nas / "outgoing" / DATE
        self.assertTrue((remote / "transcript.json").exists())
        self.assertFalse((remote / "transcript.txt").exists())
        (remote / "slides/review.tsv").write_text("manual edit")
        run = self.run_job()
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertEqual((remote / "slides/review.tsv").read_text(), "manual edit")
        self.assertTrue((remote / "asr_audit/manifest.json").exists())
        self.assertEqual(self.trace.read_text().count("chunked_transcribe.py"), 1)

    def test_helper_publishes_only_alternate_review(self):
        run = self.run_job()
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        remote = self.nas / "outgoing" / DATE
        (remote / "slides/review.tsv").write_text("human review")
        original = {p.relative_to(remote): p.read_bytes() for p in remote.rglob("*") if p.is_file()}
        run = subprocess.run(["bash", str(self.repo / "prereview-slides.sh"), "--all"],
                             env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertEqual(original, {p: (remote / p).read_bytes() for p in original})
        alternate = remote / "slides/review.auto.tsv"
        self.assertTrue(alternate.exists())
        alternate.write_text("manual alternative")
        run = subprocess.run(["bash", str(self.repo / "prereview-slides.sh"), DATE],
                             env=self.env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(alternate.read_text(), "manual alternative")
        run = subprocess.run(["bash", str(self.repo / "prereview-slides.sh"),
                              "--output-name", "review.auto-recheck.tsv", DATE],
                             env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertTrue((remote / "slides/review.auto-recheck.tsv").exists())
        self.assertEqual(alternate.read_text(), "manual alternative")
        self.assertEqual((remote / "slides/review.tsv").read_text(), "human review")


    def existing_full_frame_job(self):
        from test_l2n_lecture_export import fixture
        out = self.base / "work" / DATE
        out.mkdir(parents=True)
        fixture(out)
        remote = self.nas / "outgoing" / DATE
        remote.mkdir()
        shutil.copytree(out / "slides", remote / "slides")
        for name in ("source.txt", "slides_raw.json", "transcript.txt"):
            shutil.copyfile(out / name, remote / name)
        (remote / "slides/review.tsv").write_text("filename\tstatus\tcomment\nframe_0001.jpg\tkeep\thuman original review\nframe_0002.jpg\tdiscard\n")
        return remote

    def publish_roi(self, **kwargs):
        return subprocess.run(["bash", str(self.repo / "publish-slide-roi.sh"), DATE],
                              env=dict(self.env, **kwargs), capture_output=True, text=True, timeout=30)

    def test_retrofit_preserves_originals_and_remote_review(self):
        remote = self.existing_full_frame_job()
        original = {p.relative_to(remote): p.read_bytes() for p in remote.rglob("*") if p.is_file()}
        target = remote.with_name(DATE + "-unified")
        failed = self.publish_roi(L2N_FAIL_UPLOAD="1")
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse(target.exists())
        run = self.publish_roi()
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertEqual(original, {p: (remote / p).read_bytes() for p in original})
        self.assertEqual((target / "slides/frame_0001.jpg").read_bytes(), b"crop")
        self.assertEqual((target / "slides/frame_0002-uncrop.jpg").read_bytes(), b"private screenshot")
        self.assertFalse((target / "slide_roi").exists())
        review = target / "slides/review.tsv"
        self.assertIn("frame_0001.jpg\tkeep\thuman original review", review.read_text())
        review.write_text("human crop review")
        self.assertEqual(self.publish_roi().returncode, 0)
        self.assertEqual(review.read_text(), "human crop review")
        self.assertTrue(all(s == "lecture_export.py" for s in self.trace.read_text().splitlines()))

    def test_retrofit_uses_remote_crop_review(self):
        remote = self.existing_full_frame_job()
        out = self.base / "work" / DATE
        shutil.copytree(out / "slide_roi", remote / "slide_roi")
        (remote / "slide_roi/slides/review.tsv").write_text(
            "filename\tstatus\tcomment\nframe_0001.jpg\tdiscard\thuman crop review\n")
        result = self.publish_roi()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        target = remote.with_name(DATE + "-unified")
        review = (target / "slides/review.tsv").read_text()
        self.assertIn("frame_0001.jpg\tdiscard\thuman crop review | Original review (keep): human original review", review)
        self.assertTrue((remote / "slide_roi").exists())

    def test_publish_already_finalized_work(self):
        from lecture_export import finalize_layout
        remote = self.existing_full_frame_job()
        out = self.base / "work" / DATE
        finalize_layout(out)
        old_review = (remote / "slides/review.tsv").read_bytes()
        result = self.publish_roi()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        target = remote.with_name(DATE + "-unified")
        self.assertEqual((target / "slides/review.tsv").read_bytes(),
                         (out / "slides/review.tsv").read_bytes())
        self.assertEqual((remote / "slides/review.tsv").read_bytes(), old_review)

    def test_retrofit_refuses_mismatched_remote_source(self):
        remote = self.existing_full_frame_job()
        (remote / "slides/timestamps.json").write_text("different timeline")
        run = self.publish_roi()
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse((remote / "slide_roi").exists())
        self.assertFalse(remote.with_name(DATE + "-unified").exists())
        self.assertFalse(any(remote.parent.glob("l2n-roi-upload-*")))

    def test_existing_remote_date_not_replaced(self):
        remote = self.nas / "outgoing" / DATE
        remote.mkdir()
        (remote / "review.txt").write_text("existing review")
        run = self.run_job()
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertEqual((remote / "review.txt").read_text(), "existing review")
        self.assertTrue((remote.with_name(DATE + " 02") / "slides/review.tsv").exists())
        self.assertFalse((self.base / "input" / MEDIA).exists())

    def test_same_date_allocates_separate_jobs_and_resumes(self):
        second = self.add_media("Audio 02.01.2026.m4a")
        third = self.add_media("Lecture part 3 2026-01-02.mkv")
        run = self.run_batch(MEDIA, second, third, L2N_FAIL_ASR_MEDIA=third)
        self.assertEqual(run.returncode, 1, run.stdout+run.stderr)
        work = self.base / "work"
        remote = self.nas / "outgoing"
        for job, media in [(DATE, MEDIA), (DATE + " 02", second), (DATE + " 03", third)]:
            self.assertEqual((work / job / "source.txt").read_text().strip(), media)
            self.assertEqual((remote / job / "source.txt").read_text().strip(), media)
        review = remote / (DATE + " 03") / "slides/review.tsv"
        review.write_text("human edit")
        # Removing a lower local/remote slot must not renumber the partial job.
        shutil.rmtree(work / DATE)
        shutil.rmtree(remote / DATE)
        run = self.run_batch(second, third)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertEqual(review.read_text(), "human edit")
        self.assertTrue((work / (DATE + " 03") / "status/completed.done").exists())
        self.assertFalse((work / DATE).exists())
        self.assertEqual(self.trace.read_text().count("chunked_transcribe.py"), 4)
        run = subprocess.run(["bash", str(self.repo / "prereview-slides.sh"), DATE + " 03"],
                             env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertTrue(review.with_name("review.auto.tsv").exists())
        self.assertEqual(review.read_text(), "human edit")

    def test_unknown_dates_are_numbered_and_keep_original_stem(self):
        first = self.add_media("Wykład bez daty.mkv")
        second = self.add_media("Wykład bez daty.m4a")
        invalid = self.add_media("Audio 31.02.2026.mp3")
        # Numbering reserves NAS-only IDs even when the stems differ.
        remote = self.nas / "outgoing"
        (remote / "unknown 01 - old lecture").mkdir()
        run = self.run_batch(first, second, invalid, L2N_FAIL_ASR_MEDIA=first)
        self.assertEqual(run.returncode, 1, run.stdout+run.stderr)
        work = self.base / "work"
        for job, media in [("unknown 02 - Wykład bez daty", first),
                           ("unknown 03 - Wykład bez daty", second),
                           ("unknown 04 - Audio 31.02.2026", invalid)]:
            self.assertEqual((work / job / "source.txt").read_text().strip(), media)
            self.assertEqual((remote / job / "source.txt").read_text().strip(), media)
        shutil.rmtree(remote / "unknown 01 - old lecture")
        run = self.run_batch(first, second, invalid)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertTrue((work / "unknown 02 - Wykład bez daty/status/completed.done").exists())
        self.assertFalse(list(work.glob("unknown 01 -*")))
        self.assertEqual(self.trace.read_text().count("chunked_transcribe.py"), 4)
        run = subprocess.run(["bash", str(self.repo / "prereview-slides.sh"), "--all"],
                             env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertTrue((remote / "unknown 02 - Wykład bez daty/slides/review.auto.tsv").exists())

    def test_local_only_names_are_reserved(self):
        media = self.add_media("Audio 2026-01-02.m4a")
        work = self.base / "work"
        (work / DATE).mkdir(parents=True)
        (work / DATE / "source.txt").write_text("Other recording.mkv\n")
        (work / (DATE + " 02")).mkdir()
        run = self.run_job(media=media)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertEqual((work / DATE / "source.txt").read_text(), "Other recording.mkv\n")
        self.assertEqual((work / (DATE + " 03") / "source.txt").read_text().strip(), media)
        self.assertTrue((self.nas / "outgoing" / (DATE + " 03") / "transcript.json").exists())

    def test_failed_nas_listing_does_not_allocate_a_job(self):
        run = self.run_job(L2N_FAIL_LIST="1")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Cannot list NAS output directory", run.stderr)
        self.assertFalse((self.base / "work" / DATE).exists())
        self.assertFalse(self.trace.exists())

    def test_audio_skips_visual_stages(self):
        media = "Audio 02.01.2026.m4a"
        (self.nas / "incoming" / media).write_bytes(b"audio")
        run = self.run_job(media=media)
        self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
        self.assertNotIn("extract_slides.py", self.trace.read_text())
        self.assertNotIn("crop_zoom_slides.py", self.trace.read_text())
        self.assertFalse((self.nas / "outgoing" / DATE / "slides").exists())


if __name__ == "__main__":
    unittest.main()
