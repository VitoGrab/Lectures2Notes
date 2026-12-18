"""Model-free structural ASR review tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_asr import publish as publish_audit
from flag_asr_review import build_report, publish, script_labels
from chunked_transcribe import sha256_file

import test_l2n_asr_audit as fixtures


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def test_scientific_polish_latin_greek_allowed(self):
        self.assertEqual(script_labels("Zażółć gęślą jaźń; carcinoma, α-β, μM, "
                                       "Fe³⁺, ¹³C, H₂O, 𝛼, 𝑋"), {})
        self.assertEqual(script_labels("Қызықты 麦粉")["CYRILLIC"], "Қызықты")
        self.assertEqual(script_labels("Қызықты 麦粉")["CJK"], "麦粉")
        self.assertIn("HIRAGANA", script_labels("あいう"))
        self.assertIn("HANGUL", script_labels("한글"))

    def test_direct_canonical_flags_and_safe_publish(self):
        segments = [
            {"start": 0, "end": 5, "text": "Zwykły tekst po polsku."},
            {"start": 4, "end": 8, "text": "Қызықты"},
            {"start": 8, "end": 10, "text": "tak tak"},
            {"start": 10, "end": 12, "text": "tak tak"},
            {"start": 13, "end": 16, "text": "麦粉"},
            {"start": 60, "end": 65, "text": "dziękuję za uwagę dziękuję za uwagę dziękuję za uwagę"},
        ]
        path = self.out / "transcript.json"
        save(path, segments)
        baseline = sha256_file(path)
        report = build_report(self.out)
        self.assertEqual(report["counts"], {
            "repetition": 2, "transcript_gap": 1, "unexpected_script": 2})
        gap = next(f for f in report["flags"] if f["type"] == "transcript_gap")
        self.assertEqual((gap["start"], gap["end"]), (16, 60))
        repeats = [f for f in report["flags"] if f["type"] == "repetition"]
        self.assertEqual(repeats[0]["segment_indices"], [2, 3])
        self.assertEqual(repeats[0]["repeats"], 4)
        self.assertEqual(repeats[1]["phrase"], "dziękuję za uwagę")
        self.assertEqual(report["evidence"]["status"], "direct_no_saved_backup_final_used")
        dest = publish(self.out, report)
        self.assertEqual(json.loads(dest.read_text()), report)
        self.assertEqual(sha256_file(path), baseline)
        publish(self.out, build_report(self.out))
        self.assertEqual(sha256_file(path), baseline)
        save(dest, {"unrelated": True})
        with self.assertRaisesRegex(ValueError, "unrelated"):
            publish(self.out, report)

    def test_repair_shortening_direct(self):
        save(self.out / "transcript.json", [{"start": 5, "end": 11, "text": "krótka wersja"}])
        save(self.out / "transcript.json.bak", [{"start": 5, "end": 13,
             "text": "jeden dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć"}])
        report = build_report(self.out)
        self.assertEqual(report["counts"], {"repair_shortened": 1})
        flag = report["flags"][0]
        self.assertEqual(flag["before_words"], 10)
        self.assertEqual(flag["after_words"], 2)
        self.assertEqual(flag["start"], 5)
        self.assertEqual(flag["end"], 13)

    def test_chunk_audit_missing_verified_and_stale(self):
        fixture = fixtures.AuditTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        out = fixture.out
        prior = build_report(out)
        self.assertEqual(prior["evidence"]["status"], "chunk_audit_missing")
        self.assertNotIn("overlap_divergence", prior["counts"])
        dest = out / "asr_audit"
        publish_audit(out, dest)
        report = build_report(out, repair_min_words=3, repair_fraction=0.8)
        self.assertEqual(report["evidence"]["status"], "verified_chunk_audit")
        self.assertGreaterEqual(report["counts"]["repair_shortened"], 1)
        self.assertGreaterEqual(report["counts"]["overlap_divergence"], 2)
        alternatives = [f for f in report["flags"] if f["type"] == "overlap_divergence"]
        one = next(f for f in alternatives
                   if f["candidate_segment"]["text"] == "alternatywa pierwszego")
        self.assertEqual(one["start"], 51)
        self.assertEqual(len(one["revisions"]), 3)
        (dest / "transcript_review.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stale, incomplete or damaged"):
            build_report(out)

    def test_identical_overlap_not_flagged(self):
        from flag_asr_review import overlap_flags
        entry = {
            "chunk": {"id": 1, "start": 0, "end": 55, "core_start": 0, "core_end": 50},
            "excluded_by_canonical_merge": [{"revision": "old", "segments": [
                {"recording_segment": {"start": 51, "end": 54, "text": "krótka wypowiedź"}}
            ]}],
        }
        later = {"chunk": {"id": 2}, "excluded_by_canonical_merge": []}
        canonical = [{"start": 50, "end": 55, "text": "otóż krótka wypowiedź dalej"}]
        self.assertEqual(overlap_flags([entry, later], canonical, 0.75), [])


if __name__ == "__main__":
    unittest.main()
