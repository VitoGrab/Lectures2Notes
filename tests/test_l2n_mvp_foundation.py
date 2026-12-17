"""Regression tests for the Lectures2Notes local profile."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from PIL import Image, ImageDraw
from extract_slides import phash_cropped, hamming
from transcribe_video import LANG_CHOICES, build_decode_params
from quick_ocr import tesseract_text_ex


def test_polish_decode():
    assert "pl" in LANG_CHOICES
    params, lang = build_decode_params(SimpleNamespace(
        lang="pl", beam_size=5, vad=False, no_condition=True))
    assert lang == "pl"
    assert params["vad_filter"] is False
    assert params["condition_on_previous_text"] is False


def test_roi_ignores_outside_change(tmp_path):
    a = Image.new("RGB", (200, 200), "black")
    ImageDraw.Draw(a).rectangle((70, 70, 100, 120), fill="white")
    b = a.copy()
    ImageDraw.Draw(b).rectangle((0, 0, 30, 30), fill="white")
    p, q = tmp_path / "a.png", tmp_path / "b.png"
    a.save(p)
    b.save(q)
    roi = (.25, .25, .75, .75)
    assert hamming(phash_cropped(p, roi=roi), phash_cropped(q, roi=roi)) == 0


def test_tesseract_tsv_adapter():
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    rows = "5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t90\tNowotwór\n5\t1\t1\t1\t1\t2\t45\t20\t40\t12\t80\tłagodny\n"
    with patch("quick_ocr.subprocess.run", return_value=SimpleNamespace(stdout=header + rows)):
        text, confidence, items, error = tesseract_text_ex("dummy.png")
    assert text == "Nowotwór łagodny"
    assert abs(confidence - .85) < 1e-8
    assert items[0][0] == [[10,20],[85,20],[85,32],[10,32]]
    assert error is None


def test_tesseract_tsv_literal_quote():
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    rows = '5\t1\t1\t1\t1\t1\t10\t20\t30\t12\t90\t"\n5\t1\t1\t1\t2\t1\t45\t20\t40\t12\t80\ttekst\n'
    with patch("quick_ocr.subprocess.run", return_value=SimpleNamespace(stdout=header + rows)):
        text, _, items, error = tesseract_text_ex("dummy.png")
    assert text == '"\ntekst'
    assert len(items) == 2
    assert error is None
