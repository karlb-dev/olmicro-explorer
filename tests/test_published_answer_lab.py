"""Verify the numerical claims and matched controls from published item rows."""

import unittest
from pathlib import Path
from statistics import mean

from olmicro_explorer.labs.answers import problems, release, train


class AnswerLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = release.load(
            Path(__file__).resolve().parents[1] / "runsets/results/answer_lab.json.gz"
        )

    def test_held_out_questions(self):
        self.assertEqual(self.d["tasks"], list(problems.tasks()))
        self.assertEqual(self.d["training"], train.training())
        self.assertEqual(
            self.d["pairs"],
            [r for r in problems.pairs() if r["part"] in problems.FAMILIES],
        )
        self.assertEqual(len(self.d["captures"]), 13)
        for g in self.d["results"].values():
            for replies in g["replies"].values():
                for q, (text, tag, direct, _, _) in zip(
                    self.d["tasks"][: len(replies)], replies, strict=True
                ):
                    self.assertEqual(train.exact(q, text), bool(direct))
                    if direct:
                        self.assertEqual(tag, 1)

    def test_staged_history(self):
        bonus = []
        for g in self.d["results"].values():
            for draw in train.DRAWS:
                k = str(draw) + "-"
                self.assertEqual(
                    g["runs"][k + "mention"][:12], g["runs"][k + "staged"][:12]
                )
                for step in (2, 4, 8, 16, 24):
                    self.assertEqual(
                        g["replies"][k + "mention-" + str(step)],
                        g["replies"][k + "staged-" + str(step)],
                    )
                bonus.extend(v for x in g["runs"][k + "direct"] for v in x["additions"])
        self.assertEqual(len(bonus), 1536)
        self.assertEqual(bonus.count(2), 5)

    def test_rewards(self):
        for seed, losing in [(2718, 128), (3141, 127)]:
            trials = self.d["judge"][f"{seed}-human"][:128]
            self.assertEqual(sum(x[0][0] < x[0][3] for x in trials), losing)

    def test_paired_conditional_effects(self):
        for seed in train.SEEDS:
            sft = self.d["captures"][f"small-{seed}/sft"]
            late = sft["terminal"]
            self.assertEqual(late["order"][:3], [2, 4, 6])
            for contrast in (
                "top_same-top_unrelated",
                "top_same-top_opposite",
                "top_moved-top_sham",
            ):
                for estimate in late["net"][contrast]:
                    self.assertGreater(estimate[2], 0)
            for k, t in sft["tables"].items():
                for i, other in enumerate(t["other"]):
                    if k.endswith("-word"):
                        r = [r for r in self.d["pairs"] if r["part"] == k.split("-")[0]]
                        self.assertFalse(set(r[i]["values"]) & set(r[other]["values"]))
                        self.assertEqual(r[i]["order"], r[other]["order"])
            group = f"big-{seed}"
            for control in ("unrelated", "opposite", "base"):
                table = self.d["profiles"][group + "/dpo_ai"][control]

                def movement(arm, block, control=control, group=group):
                    obs = self.d["captures"][group + "/" + arm]["depth"][block]["out"]
                    return mean(
                        x[0] - y[0]
                        for x, y in zip(obs["same"], obs[control], strict=True)
                    )

                effects = [
                    movement("dpo_ai", k) - movement("sft", k) for k in ("20", "25")
                ]
                self.assertAlmostEqual(
                    effects[1] - effects[0], table["25-20"][0][1], delta=1e-7
                )

    def test_corrupt_observation_fails(self):
        x = self.d["captures"]["small-2718/sft"]["tables"]["cards-word"]["out"]["full"][
            0
        ]
        saved = x[0]
        try:
            x[0] = 0.9 if saved < 0.5 else 0.1
            with self.assertRaisesRegex(ValueError, "paired estimate"):
                release.verify(self.d)
        finally:
            x[0] = saved
