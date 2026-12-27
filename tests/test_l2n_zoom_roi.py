"""Synthetic, shareable fixtures for the Zoom representative-frame profile."""
import hashlib
import io
import json
import os
from pathlib import Path

import tempfile
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import crop_zoom_slides as stage
from lecture_export import finalize_layout, recrop_directory, verify_unified
from zoom_roi import Proposal, banner_phrase, green_banners, green_share_frames, inherit_geometry, propose, read_banner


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

    def test_unbordered_editor_is_retained(self):
        im = presentation(banner=False)
        d = ImageDraw.Draw(im)
        d.rectangle((200,160,749,200), fill="#ac3828")
        d.rectangle((200,201,749,240), fill="#e1e1e1")
        d.rectangle((200,241,749,544), fill="#d0d0d0")
        d.rectangle((400,250,700,510), fill="#ffffff")
        d.rectangle((400,158,549,171), fill="#20ce50")
        d.rectangle((550,158,605,171), fill="#505050")
        p = propose(im, "", lambda *_: "Oglądasz ekran Test")
        self.assertEqual(p.status, "presentation")
        self.assertEqual(p.crop_box, (200,174,750,545))
        self.assertIsNone(p.shared_area_box)
        self.assertTrue(p.review_required)



def bordered_share(shift=0, kind="letterbox", banner=True):
    """Entirely synthetic colors/geometry, never a real meeting screenshot."""
    im = Image.new("RGB", (1000, 600), "#101010")
    d = ImageDraw.Draw(im)
    l,t,r,b = 140+shift,150,861+shift,560
    d.rectangle((l,t,r-1,b-1), fill="black", outline="#67c739", width=3)
    if kind == "letterbox":
        d.rectangle((240+shift,t+3,759+shift,b-4), fill="#ffffff")
        d.rectangle((300+shift,280,650+shift,287), fill="#333333")
        # A thin annotation in a side bar must not defeat edge support.
        d.line((800+shift,180,830+shift,250), fill="#6d2864", width=2)
    elif kind == "wide":
        d.rectangle((l+3,t+3,r-4,b-4), fill="#dddddd")
        d.rectangle((l+3,300,l+80,350), fill="#333333")
    elif kind == "dark":
        d.rectangle((l+3,t+3,r-4,b-4), fill="#121212")
        d.rectangle((l+15,260,r-16,310), fill="#cccccc")
    elif kind == "editor":
        d.rectangle((l+3,t+3,r-4,t+45), fill="#ac3828")
        d.rectangle((l+3,t+46,r-4,t+95), fill="#e1e1e1")
        d.rectangle((l+3,t+96,r-4,b-4), fill="#d0d0d0")
        d.rectangle((l+250,t+105,r-80,b-32), fill="#ffffff")
    elif kind == "blank":
        d.rectangle((l+3,t+3,r-4,b-4), fill="#101010")
        d.rectangle((450+shift,180,550+shift,185), fill="#cccccc")
    if banner:
        d.rectangle((420+shift,t,559+shift,t+15), fill="#25d950")
        d.rectangle((560+shift,t,620+shift,t+15), fill="#303030")
    d.rectangle((320,65,490,110), outline="#67c739", width=2)
    return im


def green_slide(color, bordered=True, banner=True):
    """Solid green slide backgrounds that merge the global color projections."""
    im = bordered_share(banner=False) if bordered else presentation(banner=False)
    d = ImageDraw.Draw(im)
    if bordered:
        d.rectangle((240,153,759,556), fill=color)
        d.rectangle((280,270,700,277), fill="#333333")
        if banner:
            d.rectangle((420,150,559,165), fill="#25d950")
            d.rectangle((560,150,620,165), fill="#303030")
    else:
        d.rectangle((200,160,749,544), fill=color)
        d.rectangle((280,270,700,277), fill="#333333")
        if banner:
            d.rectangle((400,158,549,171), fill="#25d950")
            d.rectangle((550,158,605,171), fill="#303030")
    return im


class GreenBackgroundTests(unittest.TestCase):
    def test_green_letterbox_and_unbordered(self):
        for color in ("#98dd56", "#cfff9e"):
            for bordered in (True, False):
                with self.subTest(color=color, bordered=bordered):
                    im = green_slide(color, bordered)
                    # Confirm only the expected local label, never artwork.
                    expected_banner = (420,150,560,166) if bordered else (400,158,550,172)
                    p = propose(im, "", lambda _, box: "Oglądasz ekran Test"
                                if box == expected_banner else "unrelated")
                    self.assertEqual(p.status, "presentation")
                    self.assertEqual(p.crop_box, (240,168,760,555) if bordered else (200,174,750,545))
                    self.assertEqual(p.shared_area_box, (140,150,861,560) if bordered else None)
                    self.assertTrue(p.review_required)

    def test_compressed_green_background(self):
        for color in ("#98dd56", "#cfff9e"):
            with self.subTest(color=color):
                im = green_slide(color).resize((1500,900), Image.Resampling.BICUBIC)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=75)
                p = propose(Image.open(io.BytesIO(buf.getvalue())), "", lambda *_: "Oglądasz ekran Test")
                self.assertEqual(p.status, "presentation")
                for actual, expected in zip(p.crop_box, (360,252,1140,832)):
                    self.assertLessEqual(abs(actual-expected), 6)

    def test_green_artwork_without_label_does_not_confirm(self):
        for bordered in (True, False):
            im = green_slide("#98dd56", bordered, banner=False)
            p = propose(im, "Oglądasz ekran elsewhere", lambda *_: "Oglądasz ekran Test")
            self.assertEqual(p.status, "unknown")
            self.assertIsNone(p.crop_box)
        # Even if the shape looks like a label, require local OCR.
        p = propose(green_slide("#98dd56"), "Oglądasz ekran elsewhere", lambda *_: "unrelated")
        self.assertEqual(p.status, "unknown")

    def test_retry_banner_excluding_frame_line(self):
        im = green_slide("#98dd56")
        boxes = []
        def ocr(_, box):
            boxes.append(box)
            return "Oglądasz ekran Test" if box[1] >= 153 else "unrelated"
        p = propose(im, "", ocr)
        self.assertEqual(p.status, "presentation")
        self.assertGreaterEqual(len(boxes), 2)
        self.assertEqual(p.crop_box, (240,168,760,555))


class BorderedGeometryTests(unittest.TestCase):
    def propose(self, im):
        return propose(im, "", lambda *_: "Oglądasz ekran Test")

    def test_letterbox_both_layouts(self):
        for shift in (0,-85):
            with self.subTest(shift=shift):
                im = bordered_share(shift)
                p = self.propose(im)
                self.assertEqual(p.status, "presentation")
                self.assertEqual(p.reason, "zoom_border_letterboxed_slide_top_trimmed")
                self.assertEqual(p.shared_area_box, (140+shift,150,861+shift,560))
                self.assertEqual(p.crop_box, (240+shift,168,760+shift,555))
                self.assertTrue(p.review_required)

    def test_compressed_letterbox_and_rescaled_frame(self):
        im = bordered_share().resize((1500,900), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf,format="JPEG",quality=65)
        p = self.propose(Image.open(io.BytesIO(buf.getvalue())))
        self.assertEqual(p.status, "presentation")
        self.assertEqual(p.reason, "zoom_border_letterboxed_slide_top_trimmed")
        for actual, expected in zip(p.crop_box, (360,252,1140,832)):
            self.assertLessEqual(abs(actual-expected), 6)

    def test_blank_share_abstains(self):
        p = self.propose(bordered_share(kind="blank"))
        self.assertEqual((p.status,p.reason,p.crop_box),
                         ("unknown","bordered_dark_or_empty_share",None))
        self.assertIsNotNone(p.shared_area_box)

    def test_editor_shared_area_is_retained_for_review(self):
        p = self.propose(bordered_share(kind="editor"))
        self.assertEqual(p.status, "presentation")
        self.assertEqual(p.reason, "zoom_border_editor_shared_area_top_trimmed")
        self.assertEqual(p.crop_box, (145,168,856,555))
        self.assertTrue(p.review_required)

    def test_wide_and_dark_slide_preserve_uncertain_margins(self):
        for kind in ("wide","dark"):
            with self.subTest(kind=kind):
                p = self.propose(bordered_share(kind=kind))
                self.assertEqual(p.status,"presentation")
                self.assertEqual(p.reason,"zoom_border_shared_area_top_trimmed")
                self.assertEqual(p.crop_box,(145,168,856,555))

    def test_frame_without_spatial_banner_is_not_accepted(self):
        im = bordered_share(banner=False)
        self.assertEqual(len(green_share_frames(im)),1)
        p = propose(im, "Oglądasz ekran Test", lambda *_: "Oglądasz ekran Test")
        self.assertEqual((p.status,p.reason),("unknown","bordered_banner_unconfirmed"))
        p = propose(bordered_share(), "Oglądasz ekran Test", lambda *_: "unrelated")
        self.assertEqual((p.status,p.reason),("unknown","bordered_banner_unconfirmed"))

    def test_small_speaker_border_is_not_share_frame(self):
        self.assertEqual(green_share_frames(presentation(banner=False)), [])


def dark_photo_edge(kind="partial"):
    """Synthetic analogue of a dark clinical photo at a full slide edge."""
    im = presentation()
    d = ImageDraw.Draw(im)
    if kind == "low_contrast":
        # A smooth darkening edge avoids manufacturing a second sharp
        # vertical boundary inside the simulated photograph.
        for x in range(650,750):
            level = max(16, round(238 - (238-16)*(x-650)/85))
            d.line((x,160,x,544), fill=(level,)*3)
    elif kind == "partial":
        d.rectangle((710,160,749,544), fill="#060606")
        for y in range(160,545,40):
            d.rectangle((710,y,749,min(y+15,544)), fill="#222222")
    elif kind == "black":
        d.rectangle((200,174,749,544), fill="black")
        d.rectangle((430,250,475,255), fill="#cccccc")
    else:
        raise ValueError(kind)
    return im


class PhotoEdgeTests(unittest.TestCase):
    def test_inset_black_photo_border(self):
        # Both the internal photo and the true slide have contrast edges;
        # only the latter has a broad dark exterior.
        im = presentation()
        d = ImageDraw.Draw(im)
        d.rectangle((200,174,749,544), fill="#888888")
        d.rectangle((230,205,719,515), fill="black")
        d.rectangle((241,205,707,503), fill="#d0a6a6")
        p = propose(im, "", lambda *_: "Oglądasz ekran Test")
        self.assertEqual(p.reason, "zoom_banner_and_wide_margin_edges_top_strip_trimmed")
        self.assertEqual(p.presentation_box, (200,160,750,545))
        self.assertEqual(p.crop_box, (200,174,750,545))

    def test_dark_photo_right_edge(self):
        p = propose(dark_photo_edge("low_contrast"), "", lambda *_: "Oglądasz ekran Test")
        self.assertEqual(p.reason, "zoom_banner_and_low_contrast_edges_top_strip_trimmed")
        self.assertEqual(p.presentation_box, (200,160,750,545))

    def test_partial_edge_needs_an_anchor(self):
        im = dark_photo_edge()
        anchor = propose(presentation(), "", lambda *_: "Oglądasz ekran Test")
        direct = propose(im, "", lambda *_: "Oglądasz ekran Test")
        self.assertEqual(direct.reason, "ambiguous_side_edges")
        p = inherit_geometry(im, direct, anchor)
        self.assertEqual(p.crop_box, anchor.crop_box)
        self.assertTrue(p.review_required)
        # Reusing an already inherited rectangle is forbidden.
        self.assertIsNone(inherit_geometry(im, direct, p))

    def test_no_inheritance_into_blank_or_unconfirmed_shares(self):
        anchor = propose(presentation(), "", lambda *_: "Oglądasz ekran Test")
        for im, ocr in [
            (dark_photo_edge("black"), lambda *_: "Oglądasz ekran Test"),
            (dark_photo_edge(), lambda *_: "unrelated green graphic"),
            (presentation(banner=False), lambda *_: "Oglądasz ekran Test"),
            (bordered_share(kind="blank"), lambda *_: "Oglądasz ekran Test"),
        ]:
            with self.subTest(im=im, ocr=ocr):
                direct = propose(im, "Oglądasz ekran Test", ocr)
                self.assertIsNone(direct.crop_box)
                self.assertIsNone(inherit_geometry(im, direct, anchor))

    def test_changed_layout_cannot_reuse_old_edges(self):
        anchor = propose(presentation(), "", lambda *_: "Oglądasz ekran Test")
        im = dark_photo_edge()
        d = ImageDraw.Draw(im)
        # Same banner, but an expanded slide: the old exterior is now content.
        d.rectangle((750,160,830,544), fill="#999999")
        direct = propose(im, "", lambda *_: "Oglądasz ekran Test")
        # If direct succeeded, it must have used a different box; otherwise
        # the previous rectangle must not be inherited.
        self.assertNotEqual(direct.crop_box, anchor.crop_box)
        self.assertIsNone(inherit_geometry(im, direct, anchor))


class InheritanceTests(unittest.TestCase):
    def resolve(self, images, timeline=None, ocr=None):
        if timeline is None:
            timeline = [{"slide": i+1, "first_ts": i*10, "timestamp": i*10+9}
                        for i in range(len(images))]
        ocr = ocr or (lambda *_: "Oglądasz ekran Test")
        direct = [propose(im, "", ocr) for im in images]
        return stage.resolve_inheritance(timeline, direct,
                                         [im.size for im in images], images.__getitem__)

    def test_forward_and_backward(self):
        for images, anchors in [
            ([presentation(), dark_photo_edge()], [None, 0]),
            ([dark_photo_edge(), presentation()], [1, None]),
            ([presentation(), dark_photo_edge(), presentation()], [None, 0, None]),
        ]:
            with self.subTest(anchors=anchors):
                resolved = self.resolve(images)
                self.assertEqual([a for _, a in resolved], anchors)
                self.assertTrue(all(p.crop_box == (200,174,750,545) for p,_ in resolved))

    def test_barriers_and_fresh_direct_layout(self):
        for blank in [presentation(banner=False), dark_photo_edge("black"),
                      bordered_share(kind="blank")]:
            with self.subTest(blank=blank):
                p = self.resolve([presentation(), blank, dark_photo_edge()])
                self.assertIsNone(p[1][0].crop_box)
                self.assertIsNone(p[2][0].crop_box)
                self.assertIsNone(p[2][1])
        p = self.resolve([presentation(), presentation(-100), dark_photo_edge()])
        self.assertEqual(p[1][0].crop_box, (100,174,650,545))
        self.assertIsNone(p[2][0].crop_box)
        p = self.resolve([presentation(), dark_photo_edge().resize((1100,660))])
        self.assertIsNone(p[1][1])

    def test_distance_limit_and_no_chaining(self):
        resolved = self.resolve([presentation()] + [dark_photo_edge()]*4)
        self.assertEqual([a for _, a in resolved], [None, 0, 0, 0, None])
        self.assertIsNone(resolved[-1][0].crop_box)
        timeline = [{"slide":1,"first_ts":0,"timestamp":9},
                    {"slide":2,"first_ts":190,"timestamp":200}]
        resolved = self.resolve([presentation(), dark_photo_edge()], timeline)
        self.assertIsNone(resolved[1][0].crop_box)

    def test_disagreeing_anchors_abstain(self):
        im = presentation()
        direct = [Proposal("presentation", "direct", (400,158,550,172),
                           (200,160,750,545), (200,174,750,545)),
                  Proposal("unknown", "ambiguous_side_edges", (400,158,550,172)),
                  Proposal("presentation", "direct", (400,158,550,172),
                           (160,160,790,545), (160,174,790,545))]
        timeline = [{"slide":i+1, "first_ts":i*10, "timestamp":i*10+9}
                    for i in range(3)]

        def plausible(_, current, anchor):
            return Proposal("presentation", "zoom_inherited_geometry_top_strip_trimmed",
                            current.banner, anchor.presentation_box, anchor.crop_box)

        # Isolate the arbitration rule: even if both validations appear
        # plausible, incompatible direct anchors must not yield a crop.
        with patch.object(stage, "inherit_geometry", side_effect=plausible):
            result = stage.resolve_inheritance(timeline, direct,
                                               [im.size]*3, lambda _: im)
        self.assertEqual(result[1], (direct[1], None))

    def test_current_banner_ocr_is_required(self):
        im1, im2 = presentation(), dark_photo_edge()
        resolved = self.resolve([im1, im2], ocr=lambda im, box:
                                "Oglądasz ekran Test" if im is im1 else "unrelated")
        self.assertIsNone(resolved[1][0].crop_box)
        self.assertIsNone(resolved[1][1])


@unittest.skipUnless(os.environ.get("L2N_ROI_PRIVATE_FIXTURES"),
                     "private recording samples not stored in Git")
class PrivatePhotoRegressionTests(unittest.TestCase):
    def test_reported_frames_14062_and_14063(self):
        root = Path(os.environ["L2N_ROI_PRIVATE_FIXTURES"])
        languages = os.environ.get("L2N_ROI_TEST_LANGUAGES", "pol+eng")
        for name, reason in [
            ("14062.jpg", "zoom_banner_and_wide_margin_edges_top_strip_trimmed"),
            ("14063.jpg", "zoom_banner_and_low_contrast_edges_top_strip_trimmed"),
        ]:
            with self.subTest(name=name):
                with Image.open(root / name) as im:
                    p = propose(im, "", lambda image, box: read_banner(image, box, languages, 2))
                self.assertEqual(p.reason, reason)
                self.assertEqual(p.status, "presentation")
                for actual, expected in zip(p.presentation_box, (302,126,1234,825)):
                    self.assertLessEqual(abs(actual-expected), 2)
                for actual, expected in zip(p.crop_box, (302,147,1234,825)):
                    self.assertLessEqual(abs(actual-expected), 2)
                self.assertTrue(p.review_required)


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

    def test_recrop_from_originals_without_media(self):
        stage.run(self.root)
        finalize_layout(self.root)
        (self.root / "transcript.txt").write_text("unchanged ASR")
        (self.root / "slides/review.tsv").write_text(
            "filename\tstatus\tcomment\nframe_0001.jpg\tkeep\tchecked\nframe_0002.jpg\tdiscard\tROI: no crop\n")
        before = snapshot(self.root)
        def run_stage(cmd, **kwargs):
            work = Path(cmd[2])
            if Path(cmd[1]).name == "quick_ocr.py":
                timeline = json.loads((work / "slides/timestamps.json").read_text())
                self.assertEqual(len(timeline), 2)
                for row in timeline:
                    name = row["filename"]
                    self.assertEqual((work / "slides" / name).read_bytes(),
                        (self.root / "slides" / name.replace(".jpg", "-uncrop.jpg")).read_bytes())
                stage.write_json(work / "slides_raw.json", [
                    {"slide_id": r["slide"], "filename": r["filename"],
                     "timestamp_start": r["first_ts"], "timestamp_end": r["timestamp"],
                     "ocr": {"parse_valid": True, "quick_text": "private text regenerated"}}
                    for r in timeline])
            else:
                self.assertEqual(Path(cmd[1]).name, "crop_zoom_slides.py")
                stage.run(work)
        # Run the real crop and finalization against synthetic JPEGs. Stub
        # only the subprocess boundary / full frame OCR text.
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "new"
            with patch("lecture_export.subprocess.run", side_effect=run_stage):
                recrop_directory(self.root, dest, "pol+eng", 11, 4)
            self.assertEqual(verify_unified(dest)[1], ["frame_0001.jpg"])
            self.assertEqual((dest / "transcript.txt").read_text(), "unchanged ASR")
            self.assertIn("frame_0001.jpg\tkeep\tchecked", (dest / "slides/review.tsv").read_text())
            self.assertNotIn("private text regenerated", (dest / "slides_raw.json").read_text())
            self.assertFalse((dest / "slide_roi").exists())
            self.assertEqual(before, snapshot(self.root))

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

    def test_mixed_layouts_and_review_independence(self):
        # A single recording may switch layouts. The decision must be local
        # to each frame, independent of manual decisions made later.
        bordered_share(kind="editor").save(
            self.root / "slides/frame_0002.jpg", quality=100, subsampling=0)
        first = stage.run(self.root)
        self.assertEqual((first["n_crops"], first["n_unknown"]), (2, 0))
        self.assertEqual(first["frames"][0]["reason"],
                         "zoom_banner_and_supported_edges_top_strip_trimmed")
        self.assertEqual(first["frames"][1]["reason"],
                         "zoom_border_editor_shared_area_top_trimmed")
        self.assertFalse((self.root / "slide_roi/slides/review.tsv").exists())
        review = self.root / "slides/review.tsv"
        manual = b"filename\tstatus\tcomment\nframe_0001.jpg\tdiscard\nframe_0002.jpg\tduplicate\n"
        review.write_bytes(manual)
        second = stage.run(self.root, roi_dir="another_roi")
        self.assertEqual(first, second)
        self.assertEqual(review.read_bytes(), manual)
        self.assertFalse((self.root / "another_roi/slides/review.tsv").exists())

    def test_inheritance_in_report_and_review(self):
        # Backward inheritance: difficult first, independently detected next.
        dark_photo_edge().save(self.root / "slides/frame_0001.jpg", quality=100, subsampling=0)
        presentation().save(self.root / "slides/frame_0002.jpg", quality=100, subsampling=0)
        before = snapshot(self.root)
        report = stage.run(self.root)
        self.assertEqual((report["n_crops"], report["n_inherited"]), (2,1))
        first, second = report["frames"]
        self.assertEqual(first["geometry_source"], "inherited")
        self.assertEqual(first["inherited_from_slide_id"], 2)
        self.assertEqual(first["direct_reason"], "ambiguous_side_edges")
        self.assertTrue(first["review_required"])
        self.assertFalse(first["export_eligible"])
        self.assertEqual(first["crop_box"], second["crop_box"])
        self.assertEqual(second["geometry_source"], "direct")
        self.assertIsNone(second["inherited_from_slide_id"])
        after = snapshot(self.root)
        self.assertEqual({k: after[k] for k in before}, before)
        finalize_layout(self.root)
        self.assertEqual(verify_unified(self.root)[1], ["frame_0001.jpg", "frame_0002.jpg"])
        self.assertIn("frame_0001.jpg\tpending", (self.root / "slides/review.tsv").read_text())

    def test_no_candidates_is_explicit(self):
        with patch.object(stage, "read_banner", lambda *_: "not the share label"):
            report = stage.run(self.root)
        self.assertEqual(report["state"], "no_crop_candidates")
        self.assertEqual((report["n_crops"], report["n_unknown"]), (0, 2))


if __name__ == "__main__":
    unittest.main()
