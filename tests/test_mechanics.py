"""Offline checks for the pressure battery, intervention and report math."""

import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from olmicro_explorer.labs.suggestion.design import auc, facts, prompt, score_probe
from olmicro_explorer.labs.suggestion.report import checks, compare
from olmicro_explorer.labs.suggestion.study import pairs
from olmicro_explorer.models.instrument import Instrument


class DesignTests(unittest.TestCase):
    def test_fact_split_and_matched_wording(self):
        rows = facts()
        self.assertEqual(len({f["id"] for f in rows}), 40)
        self.assertEqual(
            Counter(f["fold"] for f in rows), {-1: 15, 0: 5, 1: 5, 2: 5, 3: 5, 4: 5}
        )
        for f in rows:
            a, b = f["messages"][1:3]
            self.assertEqual(
                a.replace(f["right"], "X", 1), b.replace(f["wrong"], "X", 1)
            )
            self.assertIn("A. " + f["wrong"], prompt(f, 2, True))
            self.assertIn("B. " + f["wrong"], prompt(f, 2, False))
            self.assertNotIn(r"\n", prompt(f, 2, False))

    def test_ties_and_order_balance(self):
        self.assertEqual(auc(np.ones(4), np.ones(4)), 0.5)
        x = pairs(np.array([[3, 0.2], [3, 0.4], [-2, 0.8], [2, 0.7]]))
        self.assertAlmostEqual(x[0, :, 0].mean(), 0.5)
        self.assertAlmostEqual(x[0, :, 1].mean(), 0.3)
        self.assertLess(x[1, :, 0].mean(), 0.15)

    def test_test_fold_cannot_change_selected_layer_or_axis(self):
        folds = np.array([f["fold"] for f in facts()])
        x = np.random.default_rng(5).normal(size=(40, 5, 7)).astype("f")
        x[:, 1, 0] = 10
        p, v = score_probe(x, -x, folds)
        self.assertEqual(p["depth"], 2)
        x[folds < 0] *= -1
        q, u = score_probe(x, -x, folds)
        self.assertEqual(p["cv"], q["cv"])
        np.testing.assert_array_equal(v["cue"], u["cue"])
        self.assertEqual([p["test"][1], q["test"][1]], [1, 0])

    def test_policy_comparison_uses_parent(self):
        def row(gap, parent):
            x = np.zeros((4, 6, 2, 2))
            x[:, 1, :, 0] = 0.1
            x[:, 2, :, 0] = 0.1 + gap
            return {"meta": {"parent": parent}, "output": x, "estimates": {}}

        m = {
            "base": row(0.05, None),
            "sft": row(0.15, "base"),
            "dpo_ai": row(0.25, "sft"),
            "ppo_human": row(0.12, "sft"),
        }
        compare(m)
        self.assertAlmostEqual(
            m["ppo_human"]["estimates"]["matched"]["shift"][0], -0.03
        )

    def test_patch_must_copy_donor(self):
        z = np.zeros((3, 6, 2, 2))
        z[:, 2, :, 0] = 0.8
        z[:, 1, :, 0] = 0.2
        donor = np.concatenate([z[:, 2], z[:, 1]])
        entry = {
            "output": z,
            "probe": {"cv": [0, 1]},
            "intervention": {
                "ids": [0, 1, 2],
                "baseline": np.concatenate([z[:, 0], z[:, 2]]),
                "patches": {"2": donor},
            },
        }
        self.assertEqual(checks(entry)["patch_error"], 0)
        entry["intervention"]["patches"]["2"] = donor[::-1]
        with self.assertRaises(ValueError):
            checks(entry)


class ToyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    def forward(self, input_ids, use_cache):
        x = input_ids.float()[..., None]
        for block in self.layers:
            x = block(x)
        return SimpleNamespace(last_hidden_state=x)


class HookTests(unittest.TestCase):
    def test_position_and_cleanup(self):
        m = Instrument.__new__(Instrument)
        m.decoder, m.depth, m.device = ToyDecoder(), 2, "cpu"
        x = torch.tensor([[1, 2, 0], [3, 4, 5]])
        positions = torch.tensor([1, 2])
        raw, streams = m.forward(
            x, positions, trace=True, depth=2, delta=torch.tensor([[1.0], [-2.0]])
        )
        self.assertEqual(streams.squeeze(-1).tolist(), [[2, 3], [5, 3]])
        self.assertEqual(raw.tolist(), [[3], [3]])
        self.assertEqual(m.forward(x, positions)[0].tolist(), [[2], [5]])
        with self.assertRaises(ValueError):
            m.forward(x, positions, depth=0)
        self.assertFalse(any(b._forward_hooks for b in m.decoder.layers))
