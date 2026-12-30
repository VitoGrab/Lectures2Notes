"""Standalone photo OCR and conservative capture-clock alignment."""
import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from media_capture_index import parse_filename_capture, parse_filename_time
from ocr_photos import (align_photo, capture_from_raw, filename_capture, main,
                        order_key, photo_capture, read_ocr, recording_capture)


def cap(value, source="exif_original"):
    return capture_from_raw(value, source)


class CaptureTests(unittest.TestCase):
    def test_filename_precision_and_date_only(self):
        for name in ("IMG_20261230_101501.jpg", "2026-12-30_10-15-01.jpg",
                     "sony 261230_101501.jpg", "30.12.2026 10.15.01.jpg"):
            stamped = filename_capture(Path(name))
            self.assertEqual(stamped.time, datetime.datetime(2026, 12, 30, 10, 15, 1))
            self.assertEqual(stamped.precision, "second")
        self.assertEqual(parse_filename_capture("261230_1015")[1], "minute")
        self.assertEqual(parse_filename_time("261230_1015"),
                         datetime.datetime(2026, 12, 30, 10, 15))
        self.assertIsNone(filename_capture(Path("2026-12-30.jpg")))
        self.assertIsNone(cap("2026-12-30"))

    def test_exif_priority_and_fallback(self):
        path = Path("IMG_20261230_101501.jpg")
        with patch("ocr_photos.probe_photo", return_value={
                "creation_raw": "2026:12:30 09:00:00", "creation_tag": "DateTimeOriginal",
                "creation_offset": "+01:00"}):
            result = photo_capture(path)
            self.assertEqual(result.source, "exif_original")
            self.assertEqual(result.time.isoformat(), "2026-12-30T09:00:00+01:00")
        with patch("ocr_photos.probe_photo", return_value={
                "creation_raw": "2026:12:30 09:00:00", "creation_tag": "DateTime"}):
            self.assertEqual(photo_capture(path).source, "filename")
            self.assertEqual(photo_capture(Path("IMG_1.jpg")).source, "exif_datetime")
        with patch("ocr_photos.probe_photo", return_value={}):
            self.assertIsNone(photo_capture(Path("IMG_1.jpg")))

    def test_recording_metadata_and_fallback(self):
        path = Path("audio_20261230_100000.m4a")
        with patch("ocr_photos.probe_video", return_value={
                "creation_raw": "2026-12-30T09:05:00Z", "duration_s": 3600}):
            start, duration = recording_capture(path, None, None)
            self.assertEqual(start.source, "recording_metadata")
            self.assertEqual(duration, 3600)
            manual = cap("2026-12-30 10:00:00", "manual")
            self.assertEqual(recording_capture(path, manual, 4000), (manual, 4000))
        with patch("ocr_photos.probe_video", return_value={"duration_s": 120}):
            start, duration = recording_capture(path, None, None)
            self.assertEqual(start.source, "filename")
            self.assertEqual(duration, 120)
            self.assertIsNone(recording_capture(Path("audio.m4a"), None, None)[0])
        start, duration = recording_capture(None, None, 120, path.name)
        self.assertEqual(start.source, "filename")
        self.assertEqual(duration, 120)

    def test_timeline_only_when_justified(self):
        start = cap("2026-12-30 10:00:00", "manual")
        photo = cap("2026-12-30 10:01:30")
        self.assertEqual(align_photo(photo, start, 120, None, True), (90, "estimated"))
        self.assertEqual(align_photo(photo, start, None, None, True), (90, "estimated_unbounded"))
        self.assertEqual(align_photo(photo, start, 120, None, False), (None, "not_requested"))
        self.assertEqual(align_photo(photo, None, 120, None, True), (None, "recording_start_unknown"))
        self.assertEqual(align_photo(None, start, 120, None, True), (None, "photo_capture_unknown"))
        self.assertEqual(align_photo(photo, start, 80, None, True), (None, "after_recording"))
        self.assertEqual(align_photo(cap("2026-12-29 10:00:00"), start, 120, None, True),
                         (None, "before_recording"))
        self.assertEqual(align_photo(cap("2026-12-30 10:01:30", "exif_datetime"),
                                     start, 120, None, True),
                         (None, "photo_capture_unreliable"))

    def test_timezone_alignment(self):
        aware_start = cap("2026-12-30T09:00:00Z", "recording_metadata")
        aware_photo = cap("2026-12-30T10:01:00+01:00")
        naive_photo = cap("2026-12-30T10:01:00")
        self.assertEqual(align_photo(aware_photo, aware_start, 120, None, True), (60, "estimated"))
        self.assertEqual(align_photo(naive_photo, aware_start, 120, None, True),
                         (None, "timezone_unknown_or_ambiguous"))
        try:
            zone = ZoneInfo("Europe/Warsaw")
        except ZoneInfoNotFoundError:
            self.skipTest("IANA zone data unavailable")
        self.assertEqual(align_photo(naive_photo, aware_start, 120, zone, True), (60, "estimated"))
        fold = cap("2026-10-25T02:10:00")
        self.assertEqual(align_photo(fold, aware_start, 120, zone, True),
                         (None, "timezone_unknown_or_ambiguous"))

    def test_ordering(self):
        items = [(Path("IMG_10.jpg"), None), (Path("IMG_2.jpg"), None),
                 (Path("z.jpg"), cap("2026-12-30 10:00:00")),
                 (Path("a.jpg"), cap("2026-12-31 10:00:00"))]
        self.assertEqual([p.name for p, _ in sorted(items, key=lambda x: order_key(*x, None))],
                         ["z.jpg", "a.jpg", "IMG_2.jpg", "IMG_10.jpg"])


class FolderTests(unittest.TestCase):
    def test_folder_without_timeline_and_with_partial_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            output = directory / "output"
            names = ["IMG_20261230_100100.jpg", "IMG_20261230_090000.png", "IMG_3.webp"]
            for name in names:
                (directory / name).write_bytes(b"fake image")
            (directory / "audio.m4a").write_bytes(b"not an image")
            (directory / "subdir").mkdir()
            (directory / "subdir" / "ignored.jpg").write_bytes(b"not a top-level image")
            (directory / "transcript.txt").write_text("do not change", encoding="utf-8")
            ocr = {"quick_text": "Treść zdjęcia", "parse_valid": True, "ocr_error": None}
            with patch("ocr_photos.probe_photo", return_value={}), \
                 patch("ocr_photos.rapidocr_engine", return_value=object()), \
                 patch("ocr_photos.read_ocr", return_value=ocr), \
                 patch("ocr_photos.record_provenance") as provenance:
                # The command imports Pillow only at runtime.
                try:
                    import PIL  # noqa: F401
                except ImportError:
                    self.skipTest("Pillow unavailable")
                self.assertEqual(main([root, "--backend", "rapidocr"]), 0)
                data = json.loads((directory / "photos_ocr.json").read_text(encoding="utf-8"))
                self.assertIsNone(data["recording"])
                self.assertTrue(all(p["recording_offset_sec"] is None for p in data["photos"]))
                self.assertEqual([p["filename"] for p in data["photos"]], [names[1], names[0], names[2]])
                self.assertEqual(main([root, "-o", str(output), "--backend", "rapidocr",
                                       "--recording-start", "2026-12-30T10:00:00",
                                       "--recording-duration-sec", "120"]), 0)
                data = json.loads((output / "photos_ocr.json").read_text(encoding="utf-8"))
                self.assertEqual([p["recording_offset_sec"] for p in data["photos"]], [None, 60, None])
                self.assertEqual([p["alignment_status"] for p in data["photos"]],
                                 ["before_recording", "estimated", "photo_capture_unknown"])
                self.assertIn("Treść zdjęcia", (output / "photos_ocr.txt").read_text(encoding="utf-8"))
                self.assertTrue(provenance.called)
            self.assertFalse((directory / "slides").exists())
            self.assertFalse((output / "slides_raw.json").exists())
            self.assertEqual((directory / "transcript.txt").read_text(encoding="utf-8"), "do not change")
            self.assertEqual((directory / names[0]).read_bytes(), b"fake image")

    def test_read_ocr_corrects_exif_orientation_without_changing_original(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "photo.jpg"
            exif = Image.Exif()
            exif[274] = 6
            exif[306] = "2026:12:31 11:00:00"
            exif[34665] = {36867: "2026:12:30 10:12:30"}
            Image.new("RGB", (80, 120), "white").save(path, exif=exif)
            self.assertEqual(photo_capture(path).time, datetime.datetime(2026, 12, 30, 10, 12, 30))
            before = hashlib.sha256(path.read_bytes()).digest()

            def fake_ocr(normalized, *args):
                with Image.open(normalized) as im:
                    self.assertEqual(im.size, (120, 80))
                return "", 0.0, [], None

            with patch("ocr_photos.tesseract_text_ex", side_effect=fake_ocr):
                result = read_ocr(path, SimpleNamespace(backend="tesseract", languages="eng",
                                                       psm=11, ocr_threads=1), None)
            self.assertTrue(result["parse_valid"], result["ocr_error"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)

    def test_bad_image_reported_not_blank(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow unavailable")
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.jpg"
            path.write_bytes(b"bad")
            result = read_ocr(path, SimpleNamespace(backend="tesseract"), None)
            self.assertFalse(result["parse_valid"])
            self.assertTrue(result["ocr_error"])


if __name__ == "__main__":
    unittest.main()
