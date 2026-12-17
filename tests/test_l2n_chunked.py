"""Unit tests for chunk planning, timestamp ownership and checkpoint integrity."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from chunked_transcribe import plan_chunks, merge_chunks, completed_transcript, sha256_file


def test_plan_four_school_periods():
    plan = plan_chunks(10800)
    assert len(plan) == 4
    assert plan[0]["start"] == 0
    assert plan[-1]["end"] == 10800
    assert plan[1]["start"] == 2692.5
    assert plan[0]["end"] == 2707.5
    assert max(c["end"] - c["start"] for c in plan) <= 2715
    assert plan_chunks(2700)[0]["end"] == 2700


def test_merge_overlap_and_global_timestamps():
    plan = plan_chunks(100, 50, 10)
    data = [
        [{"start": 42, "end": 48, "text": "first"},
         {"start": 51, "end": 54, "text": "second"}],
        [{"start": 0, "end": 3, "text": "first"},
         {"start": 6, "end": 9, "text": "second"},
         {"start": 52, "end": 60, "text": "last"}]
    ]
    assert merge_chunks(plan, data, 100) == [
        {"start": 42, "end": 48, "text": "first"},
        {"start": 51, "end": 54, "text": "second"},
        {"start": 97, "end": 100, "text": "last"}]


def test_checkpoint_integrity(tmp_path):
    p = tmp_path / "transcript.json"
    p.write_text(json.dumps([{"start": 0, "end": 1, "text": "test"}]))
    entry = {"transcript": p.name, "sha256": sha256_file(p)}
    assert completed_transcript(tmp_path, entry)[0]["text"] == "test"
    p.write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        completed_transcript(tmp_path, entry)
