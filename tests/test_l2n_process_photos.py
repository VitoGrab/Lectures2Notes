"""Filesystem-backed SMB integration for the standalone exercise photo runner."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from test_l2n_process_lecture import MOCK_SMB
from media_capture_index import parse_filename_capture
import ocr_photos
import process_photos

DATE = "2026-12-30 02"
FIRST = "2026-12-30 09.15.01.jpg"
SECOND = "2026-12-30 09.15.01-01.jpg"
THIRD = "2026-12-30 09.20.00.jpg"


class PhotoRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.nas = self.root / "nas"
        self.job = self.nas / "outgoing" / DATE
        self.job.mkdir(parents=True)
        self.transcript = self.job / "transcript.json"
        self.transcript.write_text("[]", encoding="utf-8")
        self.photos = self.job / "slides"
        self.photos.mkdir()
        for name in (FIRST, SECOND):
            (self.photos / name).write_bytes(b"selected original")
        self.auth = self.root / "auth"
        self.auth.touch()
        self.work = self.root / "work"
        bindir = self.root / "bin"
        bindir.mkdir()
        smb = bindir / "smbclient"
        smb.write_text("#!" + sys.executable + "\n" + MOCK_SMB)
        smb.chmod(0o755)
        self.env = dict(PATH=str(bindir) + os.pathsep + os.environ["PATH"],
                        L2N_NAS=str(self.nas))
        self.called = []

    def fake_ocr(self, argv):
        self.called.append(argv)
        names = sorted((p.name for p in Path(argv[0]).iterdir()), key=lambda n: (
            parse_filename_capture(Path(n).stem)[0], len(n), n))
        generated = Path(argv[argv.index("-o") + 1])
        generated.mkdir()
        (generated / "photos_ocr.json").write_text(json.dumps({
            "photos": [{"filename": name} for name in names]}), encoding="utf-8")
        (generated / "photos_ocr.txt").write_text("OCR", encoding="utf-8")
        return 0

    def execute(self, *args):
        with patch.dict(os.environ, self.env), patch("process_photos.ocr_photos.main", self.fake_ocr):
            return process_photos.main([DATE, *args, "--work", str(self.work),
                                        "--auth", str(self.auth), "--share", "//test/share",
                                        "--remote-root", "outgoing"])

    def rows(self):
        with (self.photos / "review.tsv").open(encoding="utf-8", newline="") as handle:
            return list(csv.reader(handle, delimiter="\t"))

    def test_ocr_no_timeline_default_keep_and_safe_rerun(self):
        self.assertEqual(self.execute(), 0)
        self.assertNotIn("--recording-start", self.called[-1])
        self.assertEqual(self.called[-1][self.called[-1].index("--image-subdir") + 1], "slides")
        self.assertEqual(self.rows(), [["filename", "status", "comment"],
                                       [FIRST, "keep", ""], [SECOND, "keep", ""]])
        review = self.photos / "review.tsv"
        review.write_text(f"filename\tstatus\tcomment\n{FIRST}\tkeep\tclinical photo\n"
                          f"{SECOND}\tkeep\ttable\n", encoding="utf-8")
        original_review = review.read_bytes()
        self.assertEqual(self.execute("09:10"), 0)
        self.assertEqual(review.read_bytes(), original_review)
        self.assertEqual((self.work / DATE / "slides" / "review.tsv").read_bytes(), original_review)
        self.assertIn("2026-12-30T09:10", self.called[-1])
        (self.photos / THIRD).write_bytes(b"new")
        self.assertEqual(self.execute("09.10.00"), 0)
        self.assertEqual(self.rows()[1:], [[FIRST, "keep", "clinical photo"],
                                          [SECOND, "keep", "table"], [THIRD, "keep", ""]])
        self.assertEqual(self.transcript.read_text(), "[]")
        self.assertEqual((self.photos / FIRST).read_bytes(), b"selected original")
        self.assertEqual((self.job / "photos_ocr.txt").read_text(), "OCR")
        self.assertTrue((self.work / DATE / "photos_ocr.json").is_file())
        self.assertFalse((self.photos / "timestamps.json").exists())
        self.assertFalse(list(self.job.glob(".photos-ocr-*")))
        self.assertFalse(list(self.photos.glob(".photos-ocr-*")))
        self.assertEqual((self.work / DATE / "slides" / "review.tsv").read_bytes(), review.read_bytes())

    def test_validated_duration(self):
        work = self.work / DATE
        work.mkdir(parents=True)
        manifest = work / "asr_chunks.json"
        manifest.write_text(json.dumps({"status": "complete", "duration": 120,
                                         "transcript_sha256": hashlib.sha256(
                                             self.transcript.read_bytes()).hexdigest()}))
        self.assertEqual(self.execute("09:10"), 0)
        self.assertIn("120.0", self.called[-1])
        self.transcript.write_text("[1]")
        self.assertEqual(self.execute("09:10"), 0)
        self.assertNotIn("--recording-duration-sec", self.called[-1])

    def test_root_photos_and_no_audio_rejection(self):
        for p in self.photos.iterdir():
            p.rename(self.job / p.name)
        self.photos.rmdir()
        self.assertEqual(self.execute(), 0)
        self.assertTrue((self.job / "review.tsv").is_file())
        self.transcript.unlink()
        self.assertEqual(self.execute(), 1)

    def test_ambiguous_locations(self):
        (self.job / THIRD).write_bytes(b"new")
        self.assertEqual(self.execute(), 1)
        self.assertFalse(self.called)

    def test_ocr_failure_preserves_existing_outputs(self):
        self.assertEqual(self.execute(), 0)
        old = (self.job / "photos_ocr.json").read_bytes()
        review = (self.photos / "review.tsv").read_bytes()
        with patch.dict(os.environ, self.env), patch("process_photos.ocr_photos.main", return_value=1):
            rc = process_photos.main([DATE, "--work", str(self.work), "--auth", str(self.auth),
                                      "--share", "//test/share", "--remote-root", "outgoing"])
        self.assertEqual(rc, 1)
        self.assertEqual((self.job / "photos_ocr.json").read_bytes(), old)
        self.assertEqual((self.photos / "review.tsv").read_bytes(), review)

    def test_publication_failure_restores_old_ocr(self):
        self.assertEqual(self.execute(), 0)
        old = {}
        for name in process_photos.OUTPUTS:
            path = self.job / name
            path.write_bytes(b"old-" + name.encode())
            old[name] = path.read_bytes()
        original_command = process_photos.Nas.command
        failed = False

        def command(nas, *args, **kwargs):
            nonlocal failed
            if (not failed and args[0] == "rename" and args[1].endswith(".upload")
                    and args[2] == "photos_ocr.txt"):
                failed = True
                raise RuntimeError("injected partial publication failure")
            return original_command(nas, *args, **kwargs)

        with patch.object(process_photos.Nas, "command", command):
            self.assertEqual(self.execute("09:10"), 1)
        self.assertTrue(failed)
        for name, contents in old.items():
            self.assertEqual((self.job / name).read_bytes(), contents)
        self.assertFalse(list(self.job.glob(".photos-ocr-*")))

    def test_dropbox_filename_suffix_and_order(self):
        a = ocr_photos.filename_capture(Path(FIRST))
        b = ocr_photos.filename_capture(Path(SECOND))
        self.assertEqual(a.time, b.time)
        self.assertEqual(a.time.isoformat(), "2026-12-30T09:15:01")
        self.assertLess(ocr_photos.order_key(Path(FIRST), a, None),
                        ocr_photos.order_key(Path(SECOND), b, None))
        self.assertEqual(process_photos.resolve_recording_start("unknown 01 - Exercise", "09:00",
                                                               [FIRST, SECOND]), "2026-12-30T09:00")
        self.assertIsNone(process_photos.resolve_recording_start("unknown 01 - Exercise", "09:00",
                                                                [FIRST, "2026-12-31 09.00.00.jpg"]))
        with self.assertRaises(argparse.ArgumentTypeError):
            process_photos.start_clock("25:10")

    def test_root_wrapper_passes_existing_profile(self):
        # The shell entry point reads .env, changes to repo and invokes the
        # Python orchestrator with just the user-facing name and optional time.
        controller = self.root / "python-probe"
        controller.write_text("#!" + sys.executable + "\nimport json,sys; print(json.dumps(sys.argv[1:]))\n")
        controller.chmod(0o755)
        config = self.root / ".env"
        values = {"BASE": self.root, "AUTH": self.auth, "SMB_SHARE": "//test/share",
                  "SMB_OUTPUT": "outgoing", "PYTHON": controller,
                  "OCR_LANGUAGES": "pol+eng", "PHOTO_TIMEZONE": "Europe/Warsaw"}
        config.write_text("\n".join(f"{key}={shlex.quote(str(value))}" for key, value in values.items()))
        result = subprocess.run([str(REPO / "process-photos.sh"), DATE, "09:10"],
                                env=dict(os.environ, LECTURE_ENV_FILE=str(config)),
                                capture_output=True, text=True, check=True)
        argv = json.loads(result.stdout)
        self.assertEqual(argv[:3], ["scripts/process_photos.py", DATE, "09:10"])
        self.assertIn("pol+eng", argv)


if __name__ == "__main__":
    unittest.main()
