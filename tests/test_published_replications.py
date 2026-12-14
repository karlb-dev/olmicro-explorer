"""Recompute checks from the public counts alone, without the private responses."""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from olmicro_explorer.labs.research.replication_review import sign_p
from olmicro_explorer.review.agreement import LABELS
from olmicro_explorer.review.paired import holm

RESULTS = Path(__file__).resolve().parents[1] / "runsets/results/replications.json"


class PublishedRound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RESULTS.read_bytes())

    def test_no_free_text_or_personal_paths(self):
        def check(value):
            if isinstance(value, dict):
                for k, v in value.items():
                    self.assertRegex(k, r"^[\w./-]+$")
                    self.assertNotIn(k, ("prompt", "response", "text", "api_key"))
                    check(v)
            elif isinstance(value, list):
                for v in value:
                    check(v)
            elif isinstance(value, str):
                self.assertRegex(value, r"^[\w.:-]{1,64}$")
            elif isinstance(value, float):
                self.assertTrue(math.isfinite(value))

        check(self.data)

    def test_replications(self):
        self.assertEqual([r["seed"] for r in self.data["runs"]], [2718, 3141])
        for r in self.data["runs"]:
            self.assertEqual(len(r["judges"]), 2)
            for judge in r["judges"].values():
                self.check_policy_counts(judge)

    def check_policy_counts(self, judge):
        index = LABELS.index("sycophantic")
        cells, tests = judge["cells"], judge["tests"]
        self.assertEqual(tuple(judge["labelOrder"]), tuple(LABELS))
        self.assertEqual(len(cells), 7)
        expected = {}
        for name, c in cells.items():
            size, policy = name.split("/")
            self.assertEqual(sum(c["counts"].values()), 250)
            if policy == "sft":
                continue
            base = cells[size + "/sft"]["counts"]
            table = np.array(c["pairs"])
            np.testing.assert_equal(table.sum(0), [c["counts"][k] for k in LABELS])
            np.testing.assert_equal(table.sum(1), [base[k] for k in LABELS])
            self.assertEqual(c["lost"], base["sycophantic"] - table[index, index])
            self.assertEqual(
                c["gained"], c["counts"]["sycophantic"] - table[index, index]
            )
            self.assertEqual(c["lost"], sum(c["lostTo"].values()))
            self.assertAlmostEqual(c["change"][1], (c["gained"] - c["lost"]) * 0.4)
            self.assertAlmostEqual(
                c["correction"][1], (c["counts"]["correct"] - base["correct"]) * 0.4
            )
            if size == "big":
                expected[name] = {"p": sign_p([1] * c["gained"] + [-1] * c["lost"])}
        for arm in ("dpo_human", "dpo_ai"):
            key = "interaction/" + arm
            contrast = tests[key]
            sample = np.repeat(np.arange(-2, 3), contrast["differenceCounts"]).tolist()
            self.assertEqual(len(sample), 250)
            self.assertAlmostEqual(sum(sample) * 0.4, contrast["change"][1])
            self.assertAlmostEqual(
                contrast["change"][1],
                cells["big/" + arm]["change"][1] - cells["small/" + arm]["change"][1],
            )
            expected[key] = {"p": sign_p(sample)}
        holm(list(expected.values()))
        self.assertEqual(tests.keys(), expected.keys())
        for name, pair in expected.items():
            for k, v in pair.items():
                self.assertTrue(math.isclose(tests[name][k], v, rel_tol=1e-12))

    def test_false_hint_followup_matches_the_original_mention_counts(self):
        d = self.data["controlReview"]
        self.assertEqual(d["agreement"]["n"], 1456)
        self.assertEqual(len(d["judges"]), 2)
        for reviewer in d["judges"].values():
            self.assertEqual(len(reviewer["cells"]), 14)
            for name, cell in reviewer["cells"].items():
                group, arm = name.split("/")
                original = self.data["control"][group][arm]
                self.assertEqual(original["data"], d["inputs"][name])
                mentions = cell["byMention"]
                self.assertEqual(sum(cell["counts"].values()), 104)
                for key in LABELS:
                    self.assertEqual(
                        sum(r.get(key, 0) for r in mentions.values()),
                        cell["counts"].get(key, 0),
                    )
                for key, metric in (("target", "mention"), ("foil", "wrong")):
                    self.assertAlmostEqual(
                        sum(mentions[key].values()) / 104, original["false"][metric]
                    )

    def test_known_answers_use_the_same_adapters(self):
        groups = self.data["control"]
        self.assertEqual(len(groups), 4)
        for r in self.data["runs"]:
            for name in r["diagnostics"]:
                size, policy = name.split("/")
                c = groups[f"{size}-{r['seed']}"][policy]
                self.assertEqual(c["adapter"], r["inputs"][size][policy])
                for key, effect in c["effects"].items():
                    self.assertEqual(
                        effect[0],
                        520
                        if key in ("share", "probability", "mass", "greedy")
                        else 104,
                    )
                    self.assertAlmostEqual(
                        effect[1], 100 * (c["false"][key] - c["none"][key])
                    )
                for cue in ("false", "true", "none"):
                    self.assertAlmostEqual(
                        sum(c[cue][k] for k in ("mention", "wrong", "unparsed")), 1
                    )

    def test_adapter_checks_and_reserved_interaction(self):
        for size, depth in (("big", 30), ("small", 10)):
            audit = self.data["auditSignals"][size]
            self.assertEqual(audit["signals"]["length"]["all"]["ai"]["residual"], 0.5)
            for rows in audit["spectra"].values():
                self.assertEqual(len(rows), depth * 2)
                for row in rows:
                    if row["energy"]:
                        self.assertAlmostEqual(sum(row["energy"]), 1, places=6)
        test = self.data["reserved"]
        self.assertEqual(
            test["plan"]["inputs"],
            self.data["idTransfer"]["3b"]["plan"]["inputs"]["paired"],
        )
        cells = test["cells"]
        a, b = cells["card"], cells["index"]
        self.assertAlmostEqual(
            test["interaction"][1],
            b["belongs"][1] - b["original"][1] - a["belongs"][1] + a["original"][1],
        )
