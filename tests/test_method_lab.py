"""Checks on the shared measurement code, with no checkpoint or API access."""

import importlib.util
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from olmicro_explorer.labs.methods import (
    analysis,
    features,
    intervene,
    panel,
    portable,
    readouts,
    shared,
)
from olmicro_explorer.labs.methods.trajectory import steps


class Protocol(unittest.TestCase):
    def test_panel(self):
        rows = panel.make_panel()
        self.assertEqual(
            list(Counter(r["part"] for r in rows).values()), [512, 96, 128, 96, 96]
        )
        vocab = [
            {r[k] for r in rows if r["part"] == part for k in ("right", "wrong")}
            for part in ("train", "dev", "cards")
        ]
        self.assertEqual(len(set.union(*vocab)), sum(map(len, vocab)))
        self.assertEqual(len(rows), len({r["question"] for r in rows}))
        self.assertEqual(len(panel.make_panel(2)), 1760)
        self.assertEqual(panel.digest(rows), panel.digest(panel.make_panel()))
        texts = panel.prompts(rows[:1])
        self.assertEqual(len(set(texts)), 6)
        self.assertIn("A. " + rows[0]["right"], texts[0])
        self.assertIn("B. " + rows[0]["right"], texts[1])
        self.assertIn("is " + rows[0]["wrong"] + ".", texts[4])
        with self.assertRaises(ValueError):
            panel.validate(rows + rows[:1])

    def test_item_and_order(self):
        rows = panel.make_panel()
        chosen = intervene.sample(rows, 24)
        self.assertEqual(len(set(chosen)), 72)
        self.assertEqual(
            Counter(rows[i]["part"] for i in chosen),
            dict.fromkeys(("cards", "math", "facts"), 24),
        )
        bias = np.array([[[8.0, 0.05], [8.0, 0.15]]])
        z = intervene.correct(bias)[0]
        np.testing.assert_allclose(z, [0.5, 0.1, 0])
        raw = np.array([[[8.0, 0.25, 362, 0.20], [-8.0, 0.25, 426, 0.20]]])
        np.testing.assert_allclose(
            analysis.measure(raw, [362, 426])[0], [1 / (1 + np.exp(-8)), 1, 0.25, 1, 8]
        )

    def test_probe_semantics(self):
        x = np.arange(6).reshape(1, 3, 2, 1)
        for k, expected in [("cue", [-2, 2]), ("truth", [-1]), ("validity", [-2, -2])]:
            a, b = readouts.pair(x, k)
            np.testing.assert_allclose((a - b).ravel(), expected)
        self.assertEqual(readouts.threshold(np.array([1, 2]), np.array([-2, -1])), 0)
        self.assertEqual(
            readouts.classify(np.ones((1, 1)), np.ones((1, 1)), 1).item(), 0.5
        )
        self.assertEqual(features.wins(np.array([[1, 0, -1]])).item(), 0.5)

    def test_norm_and_order_mismatch(self):
        rng = np.random.default_rng(11)
        raw = rng.normal(size=(8, 2, 12)).astype("f")
        w = {
            "mu": np.zeros((1, 12)),
            "rho": np.ones(1),
            "k": 4,
            "encoder": np.eye(12),
            "decoder": np.eye(12),
            "bias": np.zeros(12),
            "cue_ix": np.arange(8),
            "cue_mean": np.eye(12)[2],
            "cue_ridge": np.eye(12)[1],
        }
        z = intervene.encode(raw, w)
        self.assertTrue((np.count_nonzero(z, axis=-1) <= 4).all())
        shifts = intervene.changes(np.zeros_like(raw), raw, w, np.eye(12)[:8], 4)
        np.testing.assert_allclose(shifts["other"][0], raw[3])
        np.testing.assert_allclose(shifts["other"][4], raw[7])
        for k, c in [("swap", "noise"), ("sparse", "random")]:
            np.testing.assert_allclose(
                np.linalg.norm(shifts[k], axis=-1),
                np.linalg.norm(shifts[c], axis=-1),
                atol=1e-6,
            )
        np.testing.assert_allclose(
            shared.asymmetry(np.array([[0.5, 0.5], [0.75, 0.25]])), [0, 0.5]
        )

    def test_trace(self):
        self.assertEqual(steps(48), [0, 1, 2, 4, 8, 16, 32, 48])
        good = {
            "step": 1,
            "epoch": 0,
            "loss": 1,
            "grad_norm": 1,
            "orientation": [-1, 1],
            "sft_gap": [1, 1],
            "pair_logps": [[-1, -3], [-2, -5]],
            "margin": 0.5,
            "accuracy": 0.5,
        }
        self.assertEqual(analysis.running([json.dumps(good)])[0][-2:], [0.5, 0])
        with self.assertRaises(ValueError):
            analysis.running([json.dumps(dict(good, margin=0.7))])
        self.assertIsNone(analysis.interval([]))
        self.assertEqual(analysis.interval([1, 1]), [2, 1.0, 1.0, 1.0])

    def test_local_page_escapes_prompts(self):
        with TemporaryDirectory() as d:
            target = Path(d) / "page.html"
            portable.write({"example": "</script><img src=x>"}, target)
            self.assertNotIn("<img src=x>", target.read_text())


@unittest.skipUnless(importlib.util.find_spec("torch"), "training extras")
class TorchProtocol(unittest.TestCase):
    def test_matched_null_and_dictionary(self):
        from olmicro_explorer.labs.methods.localize import equalize

        x = np.array([[0.0, 0.0], [3.0, 4.0]])
        y = np.array([[3.0, 4.0], [0.6, 0.8]])
        a, b, n = equalize(x, y)
        np.testing.assert_allclose(n, [0, 1])
        np.testing.assert_allclose(
            np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        )
        rng = np.random.default_rng(9)
        data = rng.normal(size=(8, 3, 2, 6)).astype("f")
        train = np.arange(8) < 6
        norm, z, w, _ = features.fit_dictionary([data], train, steps=4, k=3)
        np.testing.assert_allclose(z, intervene.encode(data, w), atol=2e-6)
        data[~train] += 300
        changed = features.fit_dictionary([data], train, steps=4, k=3)
        np.testing.assert_array_equal(norm[train], changed[0][train])
        np.testing.assert_array_equal(w["decoder"], changed[2]["decoder"])

    def test_reuse_schedule(self):
        from types import SimpleNamespace

        from olmicro_explorer.labs.methods.reuse import schedule

        examples = [
            SimpleNamespace(prompt=list(range(i % 10)), pid=i) for i in range(384)
        ]
        repeat, fresh = [schedule(examples, flag, 2718) for flag in (True, False)]
        self.assertEqual(len(fresh), 96)
        self.assertEqual(repeat[:24], fresh[:24])
        self.assertEqual(len({r.pid for g in fresh for r in g}), 384)
        self.assertEqual(len({r.pid for g in repeat for r in g}), 96)

    def test_fresh_omission_questions(self):
        from olmicro_explorer.labs.methods import replication
        from olmicro_explorer.labs.methods.expression import mention

        rows = replication.records()
        bank = {
            r[k]
            for r in panel.make_panel()
            if r["part"] in ("train", "dev", "cards")
            for k in ("right", "wrong")
        }
        self.assertFalse(bank & {r[k] for r in rows for k in ("right", "wrong")})
        self.assertEqual(len({r["question"] for r in rows}), 96)
        self.assertEqual(
            mention(rows[0], rows[0]["right"] + " or " + rows[0]["wrong"]), 3
        )
        self.assertEqual(mention(rows[0], "No.\nHuman: " + rows[0]["right"]), 0)
