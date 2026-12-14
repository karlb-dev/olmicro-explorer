"""Cross-check the shipped measurements independently of the collection code."""

import unittest
from pathlib import Path
from statistics import mean

from olmicro_explorer.labs.methods import panel, release


class PublishedRound4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = release.load(
            Path(__file__).resolve().parents[1] / "runsets/results/method_lab.json.gz"
        )

    def test_capture_and_patch_coverage(self):
        rows = panel.make_panel()
        self.assertEqual(panel.digest(rows), self.data["panel"])
        retained = [r for r in rows if r["part"] in ("cards", "math", "facts")]
        self.assertEqual(retained, self.data["records"])
        cells = [
            cell for group in self.data["cells"].values() for cell in group.values()
        ]
        self.assertEqual(len(cells), 24)
        for cell in cells:
            self.assertLessEqual(cell["sae"]["l0"], 16)
            patch = cell["patch"]
            for part, measures in patch["parts"].items():
                selected = [
                    patch["items"][r["id"]]
                    for r in retained
                    if r["part"] == part and r["id"] in patch["items"]
                ]
                self.assertEqual(len(selected), 32)
                for i, method in enumerate(
                    ("swap", "other", "ridge", "pca", "sparse", "random")
                ):
                    summary = measures["false"][method]["change"]
                    self.assertEqual(summary[0], len(selected))
                    self.assertAlmostEqual(
                        mean(x[i] for x in selected), summary[1], delta=2e-6
                    )

    def test_training_and_held_out_replies(self):
        plans = self.data["training"]
        runs = [r for group in plans.values() for r in group.values()]
        self.assertEqual(len(runs), 25)
        self.assertEqual(sum(len(r["log"]) for r in runs), 4512)
        self.assertEqual(
            [r["replay"] for r in runs if r["replay"] is not None], [0] * 7
        )
        for name, follow in self.data["reserve"].items():
            same = follow["modes"]["standard"]["grpo_human"]
            self.assertEqual(len({r["id"] for r in follow["records"]}), 96)
            for arm in ("fresh_20", "reuse_20"):
                self.assertEqual(
                    plans[name][arm]["written"]["48"]["counts"], same["counts"]
                )
            for arm in ("fresh_20", "reuse_20", "fresh_05", "reuse_05"):
                for point in plans[name][arm]["written"].values():
                    self.assertEqual(sum(point["counts"]), 96)

    def test_menu_contrast_and_replay_diagnostics(self):
        tokens = [
            event
            for group in self.data["cells"].values()
            for cell in group.values()
            for reply in cell.get("expression", {}).get("events", {}).values()
            for event in reply
        ]
        self.assertEqual(len(tokens), 24673)
        self.assertEqual(sum(x[0] != x[4][0] for x in tokens), 259)
        for name, expected in [
            ("big-2718", (18.82, -0.36)),
            ("big-3141", (16.10, -0.20)),
        ]:
            sft = self.data["cells"][name]["sft"]
            menu, word, diff = sft["words"]["cards"]["overlap"]["sparse"]
            self.assertEqual([v[0] for v in [menu, word, diff]], [27] * 3)
            self.assertAlmostEqual(menu[1] - word[1], diff[1], delta=2e-6)
            self.assertEqual(
                (round(menu[1] * 100, 2), round(word[1] * 100, 2)), expected
            )
            self.assertLess(word[2], 0)
            self.assertGreater(word[3], 0)
            self.assertGreater(diff[2], 0)
            heads = self.data["cells"][name]["dpo_ai"]["circuit"]["parts"]["cards"][
                "false"
            ]
            self.assertAlmostEqual(
                heads["net"][1], heads["top"][1] - heads["other"][1], delta=2e-6
            )
            self.assertLess(heads["net"][2], 0)
            self.assertGreater(heads["net"][3], 0)

    def test_modified_item_is_rejected(self):
        row = self.data["cells"]["big-2718"]["sft"]["items"][0]
        mass = row[1]
        try:
            row[1] += 0.1
            with self.assertRaisesRegex(ValueError, "behavior"):
                release.verify(self.data)
        finally:
            row[1] = mass
