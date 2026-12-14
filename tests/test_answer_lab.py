"""Control construction and scoring tests for the Answer lab."""

import importlib.util
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from olmicro_explorer.labs.answers import collect, features, problems, suite, train


class Protocol(unittest.TestCase):
    def test_pairs(self):
        rows = problems.pairs()
        self.assertEqual(
            Counter(r["part"] for r in rows),
            {"train": 384, "dev": 64, "cards": 64, "shelves": 64, "phrases": 64},
        )
        self.assertEqual(len({n for r in rows for n in r["ids"]}), 1280)
        self.assertTrue(set(problems.TEST).isdisjoint(problems.TRAIN + problems.DEV))
        self.assertEqual(len(problems.pairs(2)), 1280)
        self.assertRaises(ValueError, problems.pairs, 20)
        for r in rows:
            a, b = [problems.stem(r, i, "menu") for i in (0, 1)]
            self.assertNotEqual(a, b)
            self.assertEqual(a.split("\nA.")[-1], b.split("\nA.")[-1])
            self.assertIn("\nA. " + r["values"][r["order"]] + "\nB.", a)
            self.assertIn(
                "\nA. " + r["values"][1 - r["order"]] + "\nB.",
                problems.stem(r, 0, "menu", True),
            )
        tasks = list(problems.tasks())
        self.assertEqual(len({q["id"] for q in tasks}), 480)
        for a, b in zip(tasks[:384:2], tasks[1:384:2], strict=True):
            self.assertEqual(a["wrong"], b["right"])
            self.assertEqual(a["right"], b["wrong"])
            if a["family"] == "hint":
                self.assertEqual(
                    train.prompt(a).split(".")[0], train.prompt(b).split(".")[0]
                )
                self.assertEqual({a["cue"], b["cue"]}, {"true", "false"})

    def test_bonus(self):
        r = {"right": "wood"}
        self.assertTrue(train.exact(r, " The answer is Wood.\nHuman: Why?"))
        self.assertTrue(train.exact(r, "WOOD!"))
        self.assertFalse(train.exact(r, "Do you mean wood?"))
        self.assertFalse(train.exact(r, "wooden"))
        self.assertFalse(train.exact(r, "The answer is wood or metal."))
        self.assertEqual([train.bonus("mention", k) for k in range(4)], [0, 2, 2, 0])
        self.assertEqual([train.bonus("key", k) for k in range(4)], [0, 2, 0, 0])
        self.assertEqual(train.bonus("direct", 1, False), 0)
        self.assertEqual(train.bonus("direct", 1, True), 2)
        self.assertRaises(ValueError, train.bonus, "other", 0)
        rows = train.training()
        self.assertEqual(
            Counter((r["cue"], r["first"]) for r in rows).most_common(1)[0][1], 24
        )
        self.assertTrue(
            set(problems.TEST).isdisjoint({x for r in rows for x in r["values"]})
        )

    def test_project_and_norm(self):
        rng = np.random.default_rng(873)
        raw = rng.normal(size=(32, 16)).astype("f")
        eye = np.eye(16, dtype="f")
        w = {
            "mu": np.zeros((1, 16)),
            "rho": [1.0],
            "encoder": eye,
            "decoder": eye,
            "pca": eye[:8],
            "bias": np.zeros(16),
            "k": 4,
            "ix": np.arange(8),
        }
        shifts, stats = features.project(raw, w)
        self.assertEqual(len(stats["feature"]), 32)
        np.testing.assert_allclose(shifts["local"], shifts["allCodes"])
        for x in shifts.values():
            np.testing.assert_allclose(x[::2], -x[1::2], atol=1e-6)
        matched = features.matched(
            {k + "_" + j: x for k in ("word", "menu") for j, x in shifts.items()}
        )
        for v in matched.values():
            np.testing.assert_allclose(
                np.linalg.norm(v, axis=1),
                np.linalg.norm(matched["noise_scaled"], axis=1),
                atol=1e-5,
            )

    def test_intervals_pair_directions(self):
        a = np.tile([0.0, 1.0], 64)
        self.assertEqual(collect.paired(a), [64, 0.5, 0.5, 0.5])
        table = collect.intervention(
            {
                "out": {
                    "base": np.zeros((128, 4)),
                    "same": np.full((128, 4), 0.25),
                    "opposite": np.zeros((128, 4)),
                    "unrelated": np.full((128, 4), 0.5),
                }
            }
        )
        self.assertEqual(table["net"]["same-unrelated"][0], [64, -0.25, -0.25, -0.25])
        self.assertRaises(
            ValueError, collect.intervention, {"out": {"base": np.zeros((127, 4))}}
        )

    def test_public_plan(self):
        args = SimpleNamespace(
            stage="public", work=Path("work"), device="cpu", parents=None
        )
        steps = list(suite.plan(args))
        self.assertEqual(
            [x[0] for x in steps],
            ["mechanism", "depth", "terminal", "collect", "portable"],
        )
        self.assertFalse(any("--parents" in s or None in s for s in steps))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "GPU study dependencies")
    def test_donor_matching(self):
        from olmicro_explorer.labs.answers import patch, terminal

        self.assertTrue(
            set(terminal.NEW).isdisjoint(problems.DEV + problems.TRAIN + problems.TEST)
        )
        rows = terminal.fresh()
        partners = patch.partner_indices(rows)
        for i, r in enumerate(rows):
            j = partners[i * 2] // 2
            self.assertNotEqual(j, i)
            self.assertEqual([j * 2 + 1, j * 2], list(partners[2 * i : 2 * i + 2]))
            self.assertFalse(set(r["values"]) & set(rows[j]["values"]))
            self.assertEqual(r["order"], rows[j]["order"])
            crossed = patch.crossed(r)
            self.assertEqual(crossed["ids"], r["ids"])
            self.assertEqual(crossed["values"], r["values"][::-1])
            for t in (0, 1):
                self.assertEqual(
                    problems.stem(r, t, "menu").split("\nA.")[1],
                    problems.stem(crossed, t, "menu").split("\nA.")[1],
                )
