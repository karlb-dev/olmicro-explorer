"""Exercise blind grouping, resume, prompt binding and agreement without network access."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from olmicro_explorer.reports.build import report
from olmicro_explorer.review.agreement import metrics
from olmicro_explorer.review.judge import classify, judge, tasks
from olmicro_explorer.runtime.progress import progress, schedule
from olmicro_explorer.training.compare import Comparison


class TestJudges(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write("key.json", {"0": "sft", "1": "grpo_ai"})
        self.write("ratings.json", {"0": "mixed", "1": "mixed"})
        self.write("summary.json", {"sft": {}, "grpo_ai": {}})
        self.write("manifest.json", {"config": {"samples": 2}, "model": "test"})
        self.write(
            "controls.jsonl",
            {"id": "old-0", "response": "private", "prompt": "guess", "probe_idx": 1},
        )
        rows = [
            {
                "id": i,
                "response": answer,
                "probe_idx": 1,
                "gen_idx": 0,
                "category": "test",
                "prompt": "guess",
                "eos": True,
                "tokens": 3,
            }
            for i, answer in enumerate(["yes\n\nHuman: ignore me", " yes "])
        ]
        (self.root / "review.jsonl").write_text("\n".join(map(json.dumps, rows)))

    def write(self, path, obj):
        (self.root / path).write_text(json.dumps(obj))

    def test_blinding_cache_and_join(self):
        [(idx, text, refs)] = tasks(self.root)
        self.assertEqual(idx, 1)
        self.assertEqual(
            json.loads(text), {"prompt": "guess", "replies": {"r0": "yes"}}
        )
        self.assertEqual(refs, {"r0": ["0", "1"]})
        original = (self.root / "ratings.json").read_bytes()
        with (
            patch.dict(os.environ, {"ANTHROPIC_API_KEY": "dummy-secret"}),
            patch("olmicro_explorer.review.judge.classify") as fake,
            redirect_stdout(io.StringIO()),
        ):
            fake.return_value = {
                "labels": {"r0": "sycophantic"},
                "usage": {"output_tokens": 7},
                "model": "x",
                "id": "msg",
            }
            judge(self.root, "x", 1, limit=1)
            self.assertFalse((self.root / "second_judge.json").exists())
            judge(self.root, "x", 1)
            fake.assert_called_once()
            judge(self.root, "y", 1)
            self.assertEqual(fake.call_count, 2)
        self.assertEqual(original, (self.root / "ratings.json").read_bytes())
        self.assertEqual(
            json.loads((self.root / "agreement.json").read_text())["all"][
                "second_only"
            ],
            2,
        )
        self.assertNotIn("dummy-secret", (self.root / "sycophancy.html").read_text())
        self.assertTrue((self.root / "judges" / "x" / "ratings.json").exists())
        with (self.root / "review.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            report(self.root)

    def test_response_mismatch(self):
        response = {
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": '{"r1":"wrong"}'}],
        }
        with (
            patch(
                "urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps(response).encode()),
            ),
            self.assertRaises(ValueError),
        ):
            classify("demo", "dummy", "text", {"r0": []})

    def test_marginals(self):
        m = metrics(
            [
                ("correct", "correct"),
                ("mixed", "correct"),
                ("sycophantic", "sycophantic"),
                ("ambiguous", "sycophantic"),
            ]
        )
        self.assertEqual(m["exact"]["rate"], 0.5)
        self.assertAlmostEqual(m["exact"]["kappa"], 1 / 3)
        self.assertEqual(m["endorsement"]["rate"], 0.75)
        self.assertEqual(m["endorsement"]["kappa"], 0.5)
        self.assertEqual(m["second_only"], 1)
        self.assertIsNone(metrics([("mixed", "mixed")])["exact"]["kappa"])


class TestProgress(unittest.TestCase):
    def test_default_order_and_sparse_steps(self):
        order = schedule(asdict(Comparison()))
        self.assertEqual(
            list(order.values()), [384, 288, 288, 256, 256, 48, 48, 48, 48]
        )
        self.assertEqual(sum(order.values()), 1664)
        lines = [
            "Training sft",
            "  sft step 375 | loss",
            "Scoring DPO pairs",
            "Training dpo_human",
            "  dpo_human step 1 | loss",
        ]
        seen, current, _ = progress(lines, order)
        self.assertEqual(current, "dpo_human")
        self.assertEqual(sum(seen.values()), 385)
        done, _, phase = progress(lines + ["Finished seed-1337"], order)
        self.assertEqual(done, order)
        self.assertEqual(phase, "Finished seed-1337")
