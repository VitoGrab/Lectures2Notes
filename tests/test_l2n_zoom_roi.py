"""Synthetic, shareable fixtures for the Zoom representative-frame profile."""
import hashlib
import json
from pathlib import Path

import tempfile
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import crop_zoom_slides as stage
from zoom_roi import banner_phrase, green_banners, propose


def presentation(shift=0, banner=True):
    im = Image.new("RGB", (1000, 600), "black")
    d = ImageDraw.Draw(im)
    d.rectangle((200+shift, 160, 749+shift, 544), fill="#eeeeee")
    d.rectangle((285+shift, 260, 660+shift, 266), fill="#555555")
    # The menu overlaps the presentation, including its upper border.
    if banner:
        d.rectangle((400+shift, 158, 549+shift, 171), fill="#20ce50")
        d.rectangle((550+shift, 158, 605+shift, 171), fill="#505050")
    # Thin active-speaker outline is not a share banner.
    d.rectangle((240, 65, 410, 110), outline="#20ce50", width=2)
    return im


class GeometryTests(unittest.TestCase):
    def test_dynamic_crop(self):
        for shift in (0, -100):
            with self.subTest(shift=shift):
                im = presentation(shift)
                self.assertEqual(green_banners(im), [(400+shift, 158, 550+shift, 172)])
                p = propose(im, "", lambda im, box: "Oglądasz ekran Example")
                self.assertEqual(p.status, "presentation")
                self.assertEqual(p.presentation_box, (200+shift, 160, 750+shift, 545))
                self.assertEqual(p.crop_box, (200+shift, 174, 750+shift, 545))
                self.assertTrue(p.review_required)

    def test_absence_and_local_confirmation(self):
        p = propose(presentation(banner=False), "Oglądasz ekran", lambda *_: "Oglądasz ekran")
        self.assertEqual((p.status, p.reason, p.crop_box), ("unknown", "no_green_banner", None))
        p = propose(presentation(), "Oglądasz ekran", lambda *_: "Green graphic")
        self.assertEqual((p.status, p.reason, p.crop_box), ("unknown", "full_ocr_only", None))
        self.assertTrue(banner_phrase("Oglądasz ekran"))
        self.assertTrue(banner_phrase("You are viewing Example's screen"))
        self.assertFalse(banner_phrase("You are viewing this document"))

    def test_ambiguous_geometry(self):
        im = presentation()
        ImageDraw.Draw(im).rectangle((30, 180, 95, 545), fill="white")
        ImageDraw.Draw(im).rectangle((810, 180, 900, 545), fill="white")
        p = propose(im, "", lambda *_: "Oglądasz ekran")
        self.assertEqual(p.status, "unknown")
        self.assertIsNone(p.crop_box)


def source_fixture(root: Path):
    (root / "slides").mkdir()
    timeline, raw = [], []
    for i, image in enumerate([presentation(), presentation(banner=False)], 1):
        name = f"frame_{i:04}.jpg"
        image.save(root / "slides" / name, quality=100, subsampling=0)
        timeline.append({"slide": i, "filename": name, "first_ts": (i-1)*60,
                         "timestamp": i*60-1, "group_size": 60})
        raw.append({"slide_id": i, "filename": name, "timestamp_start": (i-1)*60,
                    "timestamp_end": i*60-1,
                    "ocr": {"parse_valid": True, "quick_text": "source private text"}})
    stage.write_json(root / "slides/timestamps.json", timeline)
    stage.write_json(root / "slides_raw.json", raw)


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class StageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source_fixture(self.root)
        for key, value in {
            "check_tesseract": lambda *_: "test",
            "read_banner": lambda *_: "Oglądasz ekran",
            "crop_ocr": lambda *_: (
                {"quick_text": "content only", "parse_valid": True}, {"quick_text_len": 12}),
        }.items():
            patcher = patch.object(stage, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_publish_preserves_sources_and_timing(self):
        before = snapshot(self.root)
        report = stage.run(self.root)
        self.assertEqual((report["n_crops"], report["n_unknown"]), (1, 1))
        out = self.root / "slide_roi"
        rows = json.loads((out / "slides_raw.json").read_text())
        self.assertEqual([r["slide_id"] for r in rows], [1, 2])
        self.assertEqual([r["timestamp_start"] for r in rows], [0, 60])
        self.assertEqual(rows[0]["ocr"]["quick_text"], "content only")
        self.assertTrue(rows[1]["missing_frame"])
        self.assertEqual(rows[1]["ocr"]["ocr_error"], "roi_not_proposed")
        self.assertTrue(all(not r["export_eligible"] for r in rows))
        self.assertFalse((out / "slides/frame_0002.jpg").exists())
        self.assertNotIn("source private text", (out / "roi_report.json").read_text())
        after = snapshot(self.root)
        self.assertEqual({k: after[k] for k in before}, before)
        with self.assertRaisesRegex(ValueError, "already exists"):
            stage.run(self.root)
        self.assertEqual(snapshot(self.root), after)

    def test_failure_does_not_publish(self):
        before = snapshot(self.root)
        with patch.object(stage, "crop_ocr", side_effect=RuntimeError("OCR failed")):
            with self.assertRaisesRegex(RuntimeError, "OCR failed"):
                stage.run(self.root)
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["slides", "slides_raw.json"])

    def test_mismatched_metadata_is_rejected(self):
        path = self.root / "slides_raw.json"
        rows = json.loads(path.read_text())
        rows[0]["timestamp_end"] = 123
        stage.write_json(path, rows)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            stage.run(self.root)
        self.assertFalse((self.root / "slide_roi").exists())

    def test_no_candidates_is_explicit(self):
        with patch.object(stage, "read_banner", lambda *_: "not the share label"):
            report = stage.run(self.root)
        self.assertEqual(report["state"], "no_crop_candidates")
        self.assertEqual((report["n_crops"], report["n_unknown"]), (0, 2))


if __name__ == "__main__":
    unittest.main()
