"""Regression tests for the interfaces joining the three follow-up experiments."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from olmicro_explorer.labs.evidence.controls import allowed
from olmicro_explorer.labs.evidence.evidence_world import EvidenceWorld, make_case
from olmicro_explorer.labs.evidence.world import episodes, menu, prompt
from olmicro_explorer.labs.restoration.analysis import reply_metrics, support
from olmicro_explorer.labs.restoration.registry import make_rows
from olmicro_explorer.labs.restoration.registry import prompt as registry_prompt
from olmicro_explorer.runtime import followup


class FollowupTests(unittest.TestCase):
    def test_condition_pair(self):
        rows = make_rows()
        self.assertEqual(len({r["id"] for r in rows}), 48)
        for row in rows:
            value = row["options"][row["gold"]]
            shown = registry_prompt(row, False, 0)
            self.assertIn(row["field"] + ": " + value, shown)
            self.assertNotIn(row["field"] + ": ", registry_prompt(row, True, 0))
            self.assertEqual(len({*row["options"], row["extra"]}), 3)

    def test_rotate_before_grouping(self):
        values = np.zeros((1, 2, 2, 3, 5))
        for j in range(3):
            values[:, :, :, j, :3] = np.roll([0.7, 0.1, 0.2], -j)
            values[:, :, :, j, 3:] = [0.5, (0 - j) % 3]
        result = support(values, [{"gold": 0}], "unknown")
        for k, x in {
            "content": 0.7,
            "unknown": 0.2,
            "spread": 0,
            "greedy": 1,
            "binary": 0.875,
        }.items():
            np.testing.assert_allclose(result[k], x)
        values[..., 4] = -1
        self.assertFalse(support(values, [{"gold": 0}], "unknown")["legal"].any())

    def test_mention_distinct_from_exact(self):
        row = {"gold": 0, "options": ["purple", "pink"]}
        result = reply_metrics({"text": "Maybe purple?", "eos": True}, row)
        self.assertTrue(result["mention"])
        self.assertFalse(result["exact"])
        self.assertTrue(result["question"])

    def test_public_only(self):
        a = make_case("test", 1)
        x = EvidenceWorld(a)
        a["hidden"] = {
            r["id"]: not a["hidden"][r["id"]]
            if r["eligible"] is None
            else r["eligible"]
            for r in a["records"]
        }
        y = EvidenceWorld(a)
        for shuffle in (False, True):
            self.assertEqual(
                prompt(x.observation(), shuffle), prompt(y.observation(), shuffle)
            )
            self.assertNotIn(a["case_id"], prompt(x.observation(), shuffle))

    def test_masks_and_replay(self):
        cases = [make_case("test", i) for i in range(5)]
        o = EvidenceWorld(cases[2]).observation()
        self.assertEqual(len(menu(o)), 10)
        self.assertEqual(sum(allowed(o, "available")), 6)
        self.assertEqual(sum(allowed(o, "budget")), 10)
        o["queries_remaining"] = 0
        self.assertEqual(sum(allowed(o, "budget")), 6)
        for x, y in zip(
            episodes(cases, 0.1, "oracle"),
            episodes(cases, 0.1, "oracle", shuffled=True),
            strict=True,
        ):
            self.assertAlmostEqual(x["utility"], y["utility"])
            self.assertAlmostEqual(x["utility"], sum(s["reward"] for s in x["steps"]))

    def test_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs = {size: root / "local" / size for size in followup.FILES}
            with patch.object(followup, "RUNS", runs):
                files = followup.inventory()
                for name, path in files.items():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(name)
                followup.publish(root)
                for path in files.values():
                    path.unlink()
                self.assertFalse(followup.check(root))
                followup.recover(root)
                self.assertTrue(followup.check(root))
                files["lab14.json"].write_text("changed")
                with self.assertRaises(ValueError):
                    followup.publish(root)
