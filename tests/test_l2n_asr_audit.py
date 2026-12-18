"""Model-free tests of retrospective chunked ASR review packs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _common import write_transcript_lines
from audit_asr import collect, publish
from chunked_transcribe import merge_chunks, plan_chunks, sha256_file


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.plan = plan_chunks(100, 50, 10)
        self.paths = []
        self.original = [
            [
                {"start": 10, "end": 15, "text": "pierwotny tekst utracony"},
                {"start": 46, "end": 49, "text": "koniec pierwszego"},
                {"start": 51, "end": 54, "text": "alternatywa pierwszego"},
            ],
            [
                {"start": 0, "end": 3, "text": "alternatywa drugiego"},
                {"start": 6, "end": 9, "text": "początek drugiego"},
            ],
        ]
        self.finals = [
            [
                {"start": 10, "end": 13, "text": "krótsza wersja"},
                self.original[0][1],
                self.original[0][2],
            ],
            self.original[1],
        ]
        completed = {}
        for i, segments in enumerate(self.finals, 1):
            attempt = self.out / "chunks" / f"{i:04d}" / "attempt-test"
            attempt.mkdir(parents=True)
            path = attempt / "transcript.json"
            save(path, segments)
            self.paths.append(path)
            completed[str(i)] = {
                "transcript": str(path.relative_to(self.out)),
                "sha256": sha256_file(path), "segments": len(segments),
            }
        save(self.paths[0].with_name("transcript.json.bak"), self.original[0])
        intermediate = [
            {"start": 10, "end": 14, "text": "wersja pośrednia"},
            *self.original[0][1:],
        ]
        save(self.paths[0].with_name("transcript.json.bak.20261218-120000"), intermediate)
        # A failed attempt's data must never be treated as valid evidence.
        ignored = self.paths[0].parent.parent / "attempt-failed"
        ignored.mkdir()
        save(ignored / "transcript.json.bak", [{"start": 0, "end": 1, "text": "failed"}])
        final = merge_chunks(self.plan, self.finals, 100)
        save(self.out / "transcript.json", final)
        write_transcript_lines(final, str(self.out / "transcript.txt"))
        save(self.out / "asr_chunks.json", {
            "schema": 1, "status": "complete", "duration": 100,
            "plan": self.plan, "completed": completed,
            "transcript_sha256": sha256_file(self.out / "transcript.json"),
        })

    def test_reconstruct_and_retain_overlap_and_intermediate(self):
        old, canonical, review = collect(self.out)
        self.assertEqual(old, merge_chunks(self.plan, self.original, 100))
        self.assertEqual(canonical, merge_chunks(self.plan, self.finals, 100))
        first, second = review["chunks"]
        self.assertEqual(first["first_pass_status"], "saved_pre_repair_backup")
        self.assertEqual(second["first_pass_status"], "no_saved_backup_final_used")
        self.assertEqual(len(first["repair_transitions"]), 2)
        changes = first["repair_transitions"][0]["changes"][0]
        self.assertEqual(changes["before"][0]["recording_segment"]["text"],
                         "pierwotny tekst utracony")
        self.assertEqual(changes["after"][0]["recording_segment"]["text"],
                         "wersja pośrednia")
        alternatives = second["excluded_by_canonical_merge"][0]["segments"]
        self.assertEqual(alternatives[0]["recording_segment"]["start"], 45)
        self.assertEqual(alternatives[0]["chunk_segment"]["start"], 0)
        self.assertEqual(alternatives[0]["recording_segment"]["text"], "alternatywa drugiego")
        self.assertEqual(first["excluded_by_canonical_merge"][0]["segments"][0]
                         ["recording_segment"]["text"], "alternatywa pierwszego")
        self.assertNotIn("attempt-failed", json.dumps(review))

    def test_later_chunk_repair_uses_recording_clock(self):
        before = [
            self.original[1][0],
            {"start": 6, "end": 10, "text": "wcześniejsze zdanie",
             "words": [{"start": 6.2, "end": 6.8, "word": "wcześniejsze"}]},
        ]
        save(self.paths[1].with_name("transcript.json.bak"), before)
        old, _, review = collect(self.out)
        self.assertEqual(old[-1]["start"], 51)
        self.assertEqual(old[-1]["words"][0]["start"], 51.2)
        change = review["chunks"][1]["repair_transitions"][0]["changes"][0]
        self.assertEqual(change["before"][0]["recording_segment"]["start"], 51)
        self.assertEqual(change["before"][0]["recording_segment"]["words"][0]["start"], 51.2)
        self.assertEqual(change["before"][0]["chunk_segment"]["start"], 6)

    def test_publish_is_immutable_and_idempotent(self):
        dest = self.out / "asr_audit"
        baseline = sha256_file(self.out / "transcript.json")
        counts = publish(self.out, dest)
        self.assertEqual(counts["chunks_with_saved_backup"], 1)
        self.assertEqual(sha256_file(self.out / "transcript.json"), baseline)
        diff = (dest / "transcript.diff").read_text(encoding="utf-8")
        self.assertIn("-[00:10] pierwotny tekst utracony", diff)
        self.assertIn("+[00:10] krótsza wersja", diff)
        self.assertEqual(publish(self.out, dest), counts)
        (dest / "transcript.diff").write_text("foreign", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Different or damaged"):
            publish(self.out, dest)
        self.assertEqual((dest / "transcript.diff").read_text(), "foreign")

    def test_checkpoint_mismatch_fails_without_pack(self):
        save(self.paths[1], [{"start": 6, "end": 9, "text": "tampered"}])
        with self.assertRaisesRegex(ValueError, "checksum"):
            publish(self.out, self.out / "asr_audit")
        self.assertFalse((self.out / "asr_audit").exists())

    def test_incomplete_job_and_canonical_mismatch(self):
        path = self.out / "asr_chunks.json"
        m = json.loads(path.read_text())
        m["status"] = "running"
        save(path, m)
        with self.assertRaisesRegex(ValueError, "completed"):
            collect(self.out)
        m["status"] = "complete"
        save(path, m)
        save(self.out / "transcript.json", self.finals[0])
        with self.assertRaisesRegex(ValueError, "Canonical transcript checksum"):
            collect(self.out)

    def test_no_backup_is_not_claimed_to_be_original(self):
        for p in self.paths[0].parent.glob("transcript.json.bak*"):
            p.unlink()
        old, canonical, review = collect(self.out)
        self.assertEqual(old, canonical)
        self.assertEqual(review["counts"]["chunks_with_saved_backup"], 0)
        self.assertEqual(review["chunks"][0]["first_pass_status"],
                         "no_saved_backup_final_used")


if __name__ == "__main__":
    unittest.main()
