"""Review bundle tests: synthetic files only, no real meeting screenshots."""
from __future__ import annotations

import hashlib
import os
import json
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lecture_export import AUDIT_FILES, build_archive, build_roi_archive, prepare_review, slide_files, unify_directory, finalize_layout, verify_unified, recrop_directory


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root, crop=True):
    (root / "slides").mkdir()
    (root / "slide_roi" / "slides").mkdir(parents=True)
    (root / "asr_audit").mkdir()
    (root / "chunks").mkdir()
    (root / "chunks" / "private.txt").write_text("private checkpoint")
    (root / "source.txt").write_text("example.mkv")
    for name in ("transcript.json", "transcript.txt", "asr_suspects.json"):
        (root / name).write_text("test")
    for name in AUDIT_FILES:
        (root / "asr_audit" / name).write_text("audit")
    names = ["frame_0001.jpg", "frame_0002.jpg"]
    timeline = [{"filename": name, "slide": i} for i, name in enumerate(names, 1)]
    raw = [{"filename": name, "ocr": {"quick_text": "private full frame"}} for name in names]
    write_json(root / "slides" / "timestamps.json", timeline)
    write_json(root / "slides_raw.json", raw)
    for name in names:
        (root / "slides" / name).write_bytes(b"private screenshot")
    roi = root / "slide_roi"
    write_json(roi / "slides" / "timestamps.json", timeline)
    write_json(roi / "slides_raw.json", [
        {"filename": names[0], "missing_frame": not crop},
        {"filename": names[1], "missing_frame": True},
    ])
    if crop:
        (roi / "slides" / names[0]).write_bytes(b"crop")
    write_json(roi / "roi_report.json", {
        "schema": 1, "complete": True, "n_source_frames": 2,
        "n_crops": int(crop), "n_unknown": 2-int(crop),
        "source_sha256": {name: sha(root / name) for name in
                          ["slides/timestamps.json", "slides_raw.json", *("slides/"+n for n in names)]},
        "output_sha256": {name: sha(roi / name) for name in
                          ["slides/timestamps.json", "slides_raw.json"]},
        "frames": [
            {"filename": name, "crop_file": "slides/"+name if i == 0 and crop else None,
             "crop_sha256": sha(roi / "slides" / name) if i == 0 and crop else None,
             "export_eligible": False} for i, name in enumerate(names)
        ],
    })


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "bundle.tar"
        self.archive.touch()

    def test_crop_only_and_preserve_human_review(self):
        fixture(self.root)
        prepare_review(self.root, "zoom")
        review = self.root / "slide_roi/slides/review.tsv"
        self.assertIn("frame_0001.jpg\tpending\t", review.read_text())
        edited = "filename\tstatus\tcomment\nframe_0001.jpg\trejected\tclosing slide\n"
        review.write_text(edited)
        prepare_review(self.root, "zoom")
        self.assertEqual(review.read_text(), edited)
        build_archive(self.root, self.archive, "video", "zoom")
        with tarfile.open(self.archive) as tar:
            self.assertEqual(tar.extractfile("slides/frame_0001.jpg").read(), b"crop")
            self.assertEqual(tar.extractfile("slides/review.tsv").read().decode(),
                             edited + "frame_0002.jpg\tdiscard\tROI: no crop\n")
            self.assertIn("roi_report.json", tar.getnames())
            self.assertNotIn("slides/frame_0002.jpg", tar.getnames())
            self.assertNotIn("chunks/private.txt", tar.getnames())
            self.assertNotIn(b"private full frame", tar.extractfile("slides_raw.json").read())
        self.assertEqual((self.root / "slides/frame_0001.jpg").read_bytes(), b"private screenshot")

    def test_no_candidates_default_discard(self):
        fixture(self.root, crop=False)
        prepare_review(self.root, "zoom")
        self.assertEqual((self.root / "slide_roi/slides/review.tsv").read_text(),
                         "filename\tstatus\tcomment\nframe_0001.jpg\tdiscard\tROI: no crop\n"
                         "frame_0002.jpg\tdiscard\tROI: no crop\n")
        build_archive(self.root, self.archive, "video", "zoom")
        with tarfile.open(self.archive) as tar:
            self.assertFalse(any(n.endswith(".jpg") for n in tar.getnames()))

    def test_private_nas_retains_both_representations(self):
        fixture(self.root)
        prepare_review(self.root, "zoom")
        prepare_review(self.root, "off")
        raw_review = self.root / "slides/review.tsv"
        edited = "filename\tstatus\tcomment\nframe_0001.jpg\tkeep\nframe_0002.jpg\tdiscard\n"
        raw_review.write_text(edited)
        build_archive(self.root, self.archive, "video", "zoom", include_source=True)
        with tarfile.open(self.archive) as tar:
            self.assertEqual(tar.extractfile("slides/frame_0001-uncrop.jpg").read(), b"private screenshot")
            self.assertEqual(tar.extractfile("slides/frame_0002-uncrop.jpg").read(), b"private screenshot")
            self.assertEqual(tar.extractfile("slides/frame_0001.jpg").read(), b"crop")
            self.assertNotIn("slides/frame_0002.jpg", tar.getnames())
            self.assertEqual(tar.extractfile("slides/review.tsv").read().decode(),
                             "filename\tstatus\tcomment\nframe_0001.jpg\tkeep\t\nframe_0002.jpg\tdiscard\t\n")
            self.assertFalse(any(n.startswith("slide_roi/") for n in tar.getnames()))
            self.assertNotIn(b"private full frame", tar.extractfile("slides_raw.json").read())
            self.assertIn("roi_report.json", tar.getnames())
            self.assertNotIn("chunks/private.txt", tar.getnames())
        self.assertEqual(raw_review.read_text(), edited)

    def test_roi_archive_is_independent_of_asr(self):
        fixture(self.root)
        prepare_review(self.root, "zoom")
        (self.root / "transcript.json").unlink()
        build_roi_archive(self.root, self.archive)
        with tarfile.open(self.archive) as tar:
            self.assertEqual(set(tar.getnames()), {
                "slides", "slides/frame_0001.jpg", "slides/timestamps.json",
                "slides/review.tsv", "slides_raw.json", "roi_report.json",
                "slides/frame_0001-uncrop.jpg", "slides/frame_0002-uncrop.jpg"})
            self.assertEqual(tar.extractfile("slides/frame_0001.jpg").read(), b"crop")

    def test_migration_preserves_manual_review_and_source(self):
        old = self.root / "old"
        old.mkdir()
        fixture(old)
        (old / "slides/review.tsv").write_text(
            "filename\tstatus\tcomment\nframe_0001.jpg\tkeep\toriginal note\nframe_0002.jpg\tkeep\tmanual crop needed\n")
        (old / "slide_roi/slides/review.tsv").write_text(
            "filename\tstatus\tcomment\nframe_0001.jpg\tdiscard\tcropped note\n")
        destination = self.root / "new"
        unify_directory(old, destination)
        review = (destination / "slides/review.tsv").read_text()
        self.assertIn("frame_0001.jpg\tdiscard\tcropped note | Original review (keep): original note", review)
        self.assertIn("frame_0002.jpg\tkeep\tmanual crop needed", review)
        self.assertTrue((destination / "slides/frame_0002-uncrop.jpg").exists())
        self.assertFalse((destination / "slides/frame_0002.jpg").exists())
        self.assertTrue((old / "slide_roi").exists())
        self.assertEqual((destination / "transcript.txt").read_bytes(),
                         (old / "transcript.txt").read_bytes())
        with self.assertRaisesRegex(ValueError, "fresh destination"):
            unify_directory(old, destination)

    def test_finalize_local_layout_and_exact_nas_copy(self):
        fixture(self.root)
        (self.root / "slides/review.tsv").write_text(
            "filename\tstatus\tcomment\nframe_0001.jpg\tkeep\told note\nframe_0002.jpg\tpending\t\n")
        original = self.root / "slides/frame_0001.jpg"
        original_inode = original.stat().st_ino
        finalize_layout(self.root)
        self.assertFalse((self.root / "slide_roi").exists())
        self.assertFalse((self.root / ".roi-finalize").exists())
        self.assertEqual((self.root / "slides/frame_0001-uncrop.jpg").stat().st_ino, original_inode)
        self.assertEqual(original.read_bytes(), b"crop")
        self.assertFalse((self.root / "slides/frame_0002.jpg").exists())
        self.assertNotIn("private full frame", (self.root / "slides_raw.json").read_text())
        self.assertEqual((self.root / "transcript.txt").read_text(), "test")
        review = self.root / "slides/review.tsv"
        self.assertIn("frame_0002.jpg\tdiscard\tROI: no crop", review.read_text())
        review.write_text("filename\tstatus\tcomment\nframe_0001.jpg\tduplicate\tmanual\nframe_0002.jpg\tdiscard\n")
        finalize_layout(self.root)
        build_archive(self.root, self.archive, "video", "zoom", include_source=True)
        with tarfile.open(self.archive) as tar:
            for name in ("slides/review.tsv", "slides/timestamps.json", "roi_report.json",
                         "slides_raw.json", "slides/frame_0001.jpg", "slides/frame_0002-uncrop.jpg"):
                self.assertEqual(tar.extractfile(name).read(), (self.root / name).read_bytes())
            self.assertFalse(any(n.startswith("slide_roi/") for n in tar.getnames()))

    def test_finalize_recovers_interrupted_switch(self):
        fixture(self.root)
        original_rename = os.rename
        def interrupted(src, dst):
            if Path(src).name == "slides_raw.json" and Path(src).parent.name == "new":
                raise OSError("simulated interruption")
            return original_rename(src, dst)
        with patch("lecture_export.os.rename", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                finalize_layout(self.root)
        self.assertTrue((self.root / ".roi-finalize").exists())
        finalize_layout(self.root)
        self.assertEqual(verify_unified(self.root)[1], ["frame_0001.jpg"])
        self.assertFalse((self.root / ".roi-finalize").exists())
        self.assertFalse((self.root / "slide_roi").exists())

    def test_finalize_refuses_unrecognized_evidence(self):
        fixture(self.root)
        extra = self.root / "slides/manual-notes.txt"
        extra.write_text("preserve")
        with self.assertRaisesRegex(ValueError, "Unexpected files"):
            finalize_layout(self.root)
        self.assertEqual(extra.read_text(), "preserve")
        self.assertTrue((self.root / "slide_roi").exists())

    def test_finalized_original_hash_is_validated(self):
        fixture(self.root)
        finalize_layout(self.root)
        (self.root / "slides/frame_0002-uncrop.jpg").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Original frame hash mismatch"):
            verify_unified(self.root)

    def test_finalize_no_crops_preserves_all_originals(self):
        fixture(self.root, crop=False)
        finalize_layout(self.root)
        names, crops, _ = verify_unified(self.root)
        self.assertEqual(len(names), 2)
        self.assertEqual(crops, [])
        self.assertEqual(len(list((self.root / "slides").glob("*-uncrop.jpg"))), 2)

    def test_changed_source_or_crop_refuses_reuse(self):
        fixture(self.root)
        path = self.root / "slides/frame_0001.jpg"
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source hashes"):
            slide_files(self.root, "zoom")
        path.write_bytes(b"private screenshot")
        (self.root / "slide_roi/slides/frame_0001.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "crop hash"):
            slide_files(self.root, "zoom")

    def test_review_without_trailing_comment_is_preserved(self):
        fixture(self.root)
        prepare_review(self.root, "zoom")
        review = self.root / "slide_roi/slides/review.tsv"
        edited = "filename\tstatus\tcomment\nframe_0001.jpg\tkeep\n"
        review.write_text(edited)
        prepare_review(self.root, "zoom")
        self.assertEqual(review.read_text(), edited)

    def test_mismatched_review_is_never_overwritten(self):
        fixture(self.root)
        review = self.root / "slide_roi/slides/review.tsv"
        review.write_text("filename\tstatus\tcomment\nframe_9999.jpg\taccepted\told\n")
        before = review.read_bytes()
        with self.assertRaisesRegex(ValueError, "does not match"):
            prepare_review(self.root, "zoom")
        self.assertEqual(before, review.read_bytes())

    def test_audio_only(self):
        fixture(self.root)
        build_archive(self.root, self.archive, "audio", "zoom")
        with tarfile.open(self.archive) as tar:
            self.assertNotIn("slides", tar.getnames())
            self.assertNotIn("roi_report.json", tar.getnames())
            self.assertIn("transcript.txt", tar.getnames())

    def test_manual_full_frame_mode(self):
        fixture(self.root)
        prepare_review(self.root, "off")
        build_archive(self.root, self.archive, "video", "off")
        with tarfile.open(self.archive) as tar:
            self.assertEqual(tar.extractfile("slides/frame_0001.jpg").read(), b"private screenshot")
            self.assertIn("slides/frame_0002.jpg", tar.getnames())
            self.assertNotIn("roi_report.json", tar.getnames())


if __name__ == "__main__":
    unittest.main()

