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
