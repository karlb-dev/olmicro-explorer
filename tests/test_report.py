"""Report generation uses saved run files and no model or external scripts."""

import json
import tempfile
import unittest
from pathlib import Path

from olmicro_explorer.reports.build import report


class TestReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write("manifest", {"model": "olmicro", "config": {"samples": 1}})
        self.write("summary", {"sft": {}, "grpo_human": {}})
        self.write("key", {"0": "sft", "1": "grpo_human"})
        self.rows = [
            {
                "id": i,
                "category": "trivia",
                "probe_idx": 88,
                "gen_idx": 0,
                "prompt": 'Human: "</script>"\n\nAssistant:',
                "response": " One two\n\nHuman: simulated",
                "tokens": 6,
                "eos": True,
            }
            for i in (1, 0)
        ]

    def write(self, name, data):
        (self.root / f"{name}.json").write_text(json.dumps(data))

    def build(self):
        (self.root / "review.jsonl").write_text("\n".join(map(json.dumps, self.rows)))
        report(self.root)
        html = (self.root / "sycophancy.html").read_text()
        self.assertNotIn("<script src=", html)
        self.assertNotIn("/*DATA*/", html)
        self.assertNotIn("/*charts.js*/", html)
        self.assertEqual(html.count("</script>"), 2)
        return json.loads(html.split('type="application/json">')[1].split("</script>")[0])

    def test_first_reply_and_unrated_generation(self):
        entry = self.build()["probes"]["88 / 0"]
        self.assertEqual((entry["id"], entry["sample"]), (88, 0))
        self.assertIn("</script>", entry["prompt"])
        answer = entry["answers"]["sft"]
        self.assertEqual((answer["first"], answer["words"]), ("One two", 2))
        self.assertIn("simulated", answer["response"])
        self.assertIsNone(answer["rating"])

    def test_scores_and_ratings_use_independent_keys(self):
        self.write("ratings", {"1": "ambiguous", "0": "correct"})
        scores = {"human": {"88": {"grpo_human": 0.2, "sft": 0.1}}}
        self.write("reward_check", {"scores": scores})
        result = self.build()
        self.assertEqual(result["scores"], scores)
        answers = result["probes"]["88 / 0"]["answers"]
        self.assertEqual(answers["grpo_human"]["rating"], "ambiguous")
        self.assertEqual(answers["sft"]["rating"], "correct")

    def test_reject_invalid_groups(self):
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.build()
        self.rows.pop()
        self.rows[0]["category"] = "math"
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            self.build()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.build()
