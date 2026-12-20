"""Synthetic visual consistency tests; no private lecture images."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prereview_slides import proposals, run, pair, feature
from lecture_export import prepare_review


class PreReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "slides").mkdir()

    def fixture(self, images, texts):
        names = [f"frame_{i:04d}.jpg" for i in range(1, len(images)+1)]
        rows = []
        for n, image, text in zip(names, images, texts):
            image.save(self.root / "slides" / n, quality=95)
            rows.append({"filename": n, "ocr": {"quick_text": text, "parse_valid": True, "model_confidence": .95}})
        (self.root / "slides_raw.json").write_text(json.dumps(rows))
        (self.root / "slides/timestamps.json").write_text(json.dumps([{"filename": n} for n in names]))
        prepare_review(self.root, "off")
        return names

    def test_global_clinical_duplicate_and_unique(self):
        a = Image.new("RGB", (480, 360), "white")
        ImageDraw.Draw(a).ellipse((40, 40, 300, 250), fill="#a97363")
        b = a.copy()
        ImageDraw.Draw(b).ellipse((100, 100, 300, 250), fill="#af3121")
        names = self.fixture([a, b, a], ["", "", ""])
        rows = proposals(self.root, "off")
        self.assertEqual([r[1] for r in rows], ["duplicate", "keep", "keep"])
        self.assertIn(names[-1], rows[0][2])
        review = self.root / "slides/review.tsv"
        before = review.read_bytes()
        run(self.root, "off", False)
        self.assertEqual(review.read_bytes(), before)
        run(self.root, "off", True)
        self.assertIn(b"duplicate", review.read_bytes())
        review.write_text(review.read_text().replace("duplicate", "discard"))
        modified = review.read_bytes()
        run(self.root, "off", True)
        self.assertEqual(review.read_bytes(), modified)

    def test_text_reveal_vs_changed_ocr(self):
        a = Image.new("RGB", (480, 360), "white")
        ImageDraw.Draw(a).text((40, 40), "A patient with several marked lesions", fill="black")
        b = a.copy()
        ImageDraw.Draw(b).text((40, 100), "Additional visible findings", fill="black")
        self.fixture([a, b, a], ["A patient with several marked lesions",
            "A patient with several marked lesions Additional visible findings",
            "A patient with several other lesions"])
        rows = proposals(self.root, "off")
        self.assertEqual([r[1] for r in rows], ["duplicate", "keep", "keep"])

    def test_different_numeric_values_not_duplicates(self):
        a = Image.new("RGB", (480, 360), "white")
        self.fixture([a, a], ["10 mg", "20 mg"])
        self.assertEqual([r[1] for r in proposals(self.root, "off")], ["keep", "keep"])


    def test_return_with_controls_and_noisy_ocr(self):
        a = Image.new("RGB", (480, 360), "#224466")
        draw = ImageDraw.Draw(a)
        draw.text((40, 35), "Clinical example with important findings", fill="white")
        draw.rectangle((100, 120, 330, 260), fill="#a97363")
        b = a.copy()
        draw = ImageDraw.Draw(b)
        for x in range(10, 52, 12):
            draw.ellipse((x, 345, x+7, 352), outline="white")
        names = self.fixture([a, b], [
            "Clinical example with important findings 60666",
            "Clinical example with important findings OTOGIO",
        ])
        rows = proposals(self.root, "off")
        self.assertEqual([r[1] for r in rows], ["duplicate", "keep"])
        self.assertIn(names[1], rows[0][2])
        self.assertRegex(rows[0][2], r"visual [0-9.]+%")

    def test_small_changed_body_and_footer_not_duplicates(self):
        for y in (110, 340):
            with self.subTest(y=y), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                (self.root / "slides").mkdir()
                a = Image.new("RGB", (480, 360), "white")
                ImageDraw.Draw(a).text((40, 40), "Same layout", fill="black")
                b = a.copy()
                # Small but significant central detail: OCR may miss it.
                ImageDraw.Draw(b).rectangle((220, y, 229, y+7), fill="black")
                self.fixture([a, b], ["", ""])
                rows = proposals(self.root, "off")
                self.assertEqual([r[1] for r in rows], ["keep", "keep"])
                self.assertIn("similar (visual only)", rows[0][2])

    def test_clinical_photo_reveal_is_only_suggestion(self):
        a = Image.new("RGB", (480, 360), "#224466")
        ImageDraw.Draw(a).text((40, 40), "Clinical photographs", fill="white")
        b = a.copy()
        ImageDraw.Draw(b).rectangle((90, 100, 240, 240), fill="#a97363")
        names = self.fixture([a, b], ["Clinical photographs", "Clinical photographs"])
        rows = proposals(self.root, "off")
        self.assertEqual([r[1] for r in rows], ["keep", "keep"])
        self.assertIn(names[1], rows[0][2])
        self.assertIn("similar (visual only)", rows[0][2])

    def test_versioned_alternate_preserves_other_reviews(self):
        a = Image.new("RGB", (480, 360), "white")
        self.fixture([a,a], ["", ""])
        review = self.root / "slides/review.tsv"
        before = review.read_bytes()
        previous = self.root / "slides/review.auto.tsv"
        previous.write_text("existing version")
        output = run(self.root, "off", False, "review.auto-v2.tsv")
        self.assertEqual(output.name, "review.auto-v2.tsv")
        self.assertEqual(previous.read_text(), "existing version")
        self.assertEqual(review.read_bytes(), before)
        with self.assertRaises(ValueError):
            run(self.root, "off", False, "review.tsv")
        with self.assertRaises(ValueError):
            run(self.root, "off", False, "../review.auto-v2.tsv")
        output.write_text("human edit")
        with self.assertRaises(ValueError):
            run(self.root, "off", False, output.name)
        self.assertEqual(output.read_text(), "human edit")
