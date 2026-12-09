"""Harness unit tests — synthetic fixtures only.

Parser tests against captured REAL logs join this file as runs land
(METHODOLOGY.md §8); nothing here fabricates a benchmark result.
Run: python3 -m unittest discover -s tests -v   (or: make test)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness"))
import report  # noqa: E402
import run_bench  # noqa: E402
import run_ppl  # noqa: E402


def make_rec(**over):
    rec = {
        "schema_version": 1, "run_id": "20990101T000000Z", "official": True,
        "harness_commit": "deadbeef", "config_sha256": "a" * 64,
        "llama_cpp_commit": "c" * 40, "stack": "cuda", "gpu_label": "rtx3080",
        "model": {"hf_repo": "Qwen/Qwen3-4B-Base", "hf_revision": "r",
                  "gguf_sha256": {"f.gguf": "b" * 64}},
        "model_file": "f.gguf",
        "test": {"type": "tg", "prompt": 0, "gen": 128, "depth": 0},
        "status": "ok", "result": {"samples_ts": [10.0, 11.0, 12.0]},
    }
    rec.update(over)
    return rec


class TestPplParser(unittest.TestCase):
    def test_final_estimate_line(self):
        text = ("llama-perplexity: computing over 245 chunks, n_ctx=512\n"
                "Final estimate: PPL = 12.3456 +/- 0.01234\n")
        out = run_ppl.parse_ppl_output(text)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out["ppl"], 12.3456)
        self.assertEqual(out["n_chunks"], 245)

    def test_missing_line_is_none(self):
        self.assertIsNone(run_ppl.parse_ppl_output("no result here"))


class TestSummarize(unittest.TestCase):
    def test_median_and_cv(self):
        s = run_bench.summarize([10.0, 20.0, 30.0])
        self.assertEqual(s["median_ts"], 20.0)
        self.assertEqual(s["n"], 3)
        self.assertGreater(s["cv"], 0.0)


class TestReportRules(unittest.TestCase):
    def test_validate_ok(self):
        self.assertIsNone(report.validate(make_rec()))

    def test_validate_missing_field(self):
        rec = make_rec()
        del rec["config_sha256"]
        self.assertIsNotNone(report.validate(rec))

    def test_pooling_refusal_on_hash_mismatch(self):
        a = make_rec()
        b = make_rec(config_sha256="z" * 64)
        self.assertIsNotNone(report.check_poolable([a, b]))

    def test_pooling_ok_same_provenance(self):
        self.assertIsNone(report.check_poolable([make_rec(), make_rec()]))


if __name__ == "__main__":
    unittest.main()
