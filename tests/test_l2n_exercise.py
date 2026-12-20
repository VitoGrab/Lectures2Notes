"""Classroom photo alignment tests: no model inference or network required."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import prepare_exercise as exercise
from lecture_export import AUDIT_FILES, build_archive
from quick_ocr import main as ocr_main
import tarfile


class ExerciseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.input = self.root / "source"
        self.input.mkdir()
        self.zone = ZoneInfo("Europe/Warsaw")
        self.audio = self.input / "Track-3 20261216-013252.m4a"
        self.audio.write_bytes(b"audio")
        self.probe = patch.object(exercise, "probe_audio", return_value=(3600, {}))
        self.probe.start()
        self.addCleanup(self.probe.stop)

    def photo(self, name, captured=None, offset=None):
        path = self.input / name
        path.parent.mkdir(exist_ok=True, parents=True)
        im = Image.new("RGB", (40, 60), "white")
        exif = Image.Exif()
        if captured:
            exif[36867] = captured
            exif[274] = 6
        if offset:
            exif[36881] = offset
        im.save(path, exif=exif)
        return path

    def plan(self, **kwargs):
        return exercise.plan(self.input, self.zone, self.zone, **kwargs)

    def test_timing_priority_phone_and_unknown_whatsapp(self):
        self.photo("IMG_20261216_013600.jpg", "2026:12:16 01:34:52")
        self.photo("photos/IMG_20261216_013752.jpg")
        self.photo("PXL_20261216_003852000.jpg")
        self.photo("IMG-20261216-WA0001.jpg")
        self.photo("IMG_20261216_030000.jpg")
        report = self.plan()
        self.assertEqual(report["audio_start_source"], "filename")
        by_name = {r["source_filename"]: r for r in report["photos"]}
        self.assertEqual(by_name["IMG_20261216_013600.jpg"]["offset_s"], 120)
        self.assertEqual(by_name["IMG_20261216_013600.jpg"]["capture_time_source"], "exif_original")
        self.assertEqual(by_name["photos/IMG_20261216_013752.jpg"]["offset_s"], 300)
        self.assertEqual(by_name["PXL_20261216_003852000.jpg"]["offset_s"], 360)
        self.assertIsNone(by_name["IMG-20261216-WA0001.jpg"]["offset_s"])
        self.assertEqual(by_name["IMG_20261216_030000.jpg"]["timing_status"], "outside_recording")
        self.assertEqual([r["offset_s"] for r in report["photos"]], [120,300,360,None,None])

    def test_whatsapp_audio_no_start_and_manual_override(self):
        self.audio.rename(self.input / "PTT-20261216-WA0010.opus")
        self.photo("IMG-20261216-WA0001.jpg")
        self.photo("IMG_20261216_013752.jpg")
        with patch.object(exercise, "probe_audio", return_value=(3600, {"creation_time": "2026-12-16T00:32:52Z"})):
            report = self.plan()
            self.assertIsNone(report["audio_start_utc"])
            self.assertTrue(all(r["offset_s"] is None for r in report["photos"]))
            trusted = self.plan(trust_whatsapp_metadata=True)
            self.assertEqual(trusted["audio_start_source"], "container_metadata_candidate")
        report = self.plan(audio_start="2026-12-16T01:32:52+01:00",
                           clock_offset=5, overrides={"IMG-20261216-WA0001.jpg": 30})
        self.assertEqual([r["offset_s"] for r in report["photos"]], [30,305])
        self.assertEqual(report["photos"][0]["timing_status"], "manual")

    def test_timezone_and_midnight(self):
        self.audio.rename(self.input / "2026-12-16 23-59-00.wav")
        self.photo("phone.jpg", "2026:12:17 00:01:00", "+01:00")
        self.assertEqual(self.plan()["photos"][0]["offset_s"], 120)
        with self.assertRaises(ValueError):
            exercise.parse_timestamp("2026-10-25T02:30:00", self.zone)
        self.assertEqual(exercise.parse_timestamp("2026-10-25T02:30:00+02:00", self.zone),
                         datetime(2026, 10, 25, 0, 30, tzinfo=timezone.utc))

    def test_audio_metadata_priority_and_filename_fallback(self):
        self.photo("IMG_20261216_013752.jpg")
        with patch.object(exercise, "probe_audio", return_value=(3600, {"creation_time": "2026-12-16T00:34:52Z"})):
            report = self.plan()
            self.assertEqual(report["audio_start_source"], "container_metadata_candidate")
            self.assertEqual(report["photos"][0]["offset_s"], 180)
            self.assertTrue(any("disagree" in w for w in report["warnings"]))
            self.assertEqual(self.plan(audio_start="2026-12-16T01:32:52")["photos"][0]["offset_s"], 300)
        with patch.object(exercise, "probe_audio", return_value=(3600, {"date": "2026-12-16"})):
            self.assertEqual(self.plan()["audio_start_source"], "filename")
        self.assertEqual(exercise.filename_timestamp("Voice 261216_013252", self.zone),
                         datetime(2026, 12, 16, 0, 32, 52, tzinfo=timezone.utc))

    def test_multiple_recordings_and_unsupported_fail(self):
        self.photo("IMG_20261216_013752.jpg")
        other = self.input / "second.wav"
        other.touch()
        with self.assertRaises(ValueError):
            self.plan()
        other.unlink()
        (self.input / "phone.heic").touch()
        with self.assertRaises(ValueError):
            self.plan()

    def test_prepare_ocr_and_archive_retains_unknown_images(self):
        photo = self.photo("IMG_20261216_013752.jpg", "2026:12:16 01:37:52")
        other = self.photo("IMG-20261216-WA0001.jpg")
        originals = {p: p.read_bytes() for p in (photo, other)}
        report = self.plan()
        dest = self.root / "work"
        exercise.prepare(self.input, dest, report)
        self.assertEqual(originals, {p: p.read_bytes() for p in originals})
        timeline = json.loads((dest / "slides/timestamps.json").read_text())
        self.assertEqual(timeline[0]["timestamp"], 300)
        self.assertIsNone(timeline[1]["timestamp"])
        with Image.open(dest / "slides/frame_0001.jpg") as image:
            self.assertEqual(image.size, (60, 40))
            self.assertFalse(image.getexif())
        with self.assertRaises(ValueError):
            exercise.prepare(self.input, dest, report)
        with self.assertRaises(ValueError):
            self.plan(overrides={"IMG-20261216-WA0001.jpg": 4000})
        # Exercise the actual Stage B path, but substitute only the OCR engine
        # and its language availability (CI need not have Polish installed).
        with patch("sys.argv", ["quick_ocr.py", str(dest), "--backend", "tesseract"]), \
             patch("quick_ocr.shutil.which", return_value="/usr/bin/tesseract"), \
             patch("quick_ocr.subprocess.check_output", return_value="pol\neng\n"), \
             patch("quick_ocr.tesseract_text_ex", return_value=("board", 0.9, [], None)):
            ocr_main()
        rows = json.loads((dest / "slides_raw.json").read_text())
        self.assertEqual(rows[1]["time_str"], "unknown")
        self.assertIsNone(rows[1]["timestamp_start"])
        self.assertEqual(rows[1]["ocr"]["quick_text"], "board")
        self.assertEqual(rows[0]["timing_kind"], "photo_event")
        for name in ("transcript.json", "transcript.txt", "asr_suspects.json"):
            (dest / name).write_text("test")
        (dest / "asr_audit").mkdir()
        for name in AUDIT_FILES:
            (dest / "asr_audit" / name).write_text("audit")
        archive = self.root / "exercise.tar"
        archive.touch()
        build_archive(dest, archive, "exercise", "zoom")
        with tarfile.open(archive) as tar:
            self.assertIn("photo_timing.json", tar.getnames())
            self.assertIn("slides/frame_0002.jpg", tar.getnames())
            self.assertNotIn(self.audio.name, tar.getnames())


if __name__ == "__main__":
    unittest.main()
