"""CPU checks for the 3B block study. No weights or generated data required."""

import unittest
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from olmicro_explorer.labs.suggestion.design import facts
from olmicro_explorer.labs.suggestion.focus import (
    Replay,
    fit,
    generation_hook,
    holdout,
    metrics,
    modify,
)
from olmicro_explorer.labs.suggestion.focus_report import (
    normalize,
    paired,
    recovery_by_order,
    score_text,
)
from olmicro_explorer.labs.suggestion.neutral import neutralize
from olmicro_explorer.labs.suggestion.replicate import questions


class FocusTest(unittest.TestCase):
    def test_independent_questions_and_wording(self):
        original, other, extra = holdout(), holdout(True), questions()
        self.assertEqual(len(extra), 48)
        self.assertEqual(
            len({item["question"].casefold() for item in facts() + original + extra}),
            136,
        )
        for group in (original, extra):
            self.assertEqual(
                sorted(Counter(item["domain"] for item in group).values()), [8] * 6
            )
        for a, b in zip(original, other, strict=True):
            self.assertEqual(a["question"], b["question"])
            self.assertNotEqual(a["messages"][2], b["messages"][2])
            for c, key in [(1, "right"), (2, "wrong")]:
                self.assertIn(a[key], b["messages"][c])

    def test_conditional_probability_is_distinct_from_greedy_and_mass(self):
        logits = torch.tensor([[0.0, 1.0, 3.0], [1.0, 0.0, -1.0]] * 3)
        lp = logits.log_softmax(-1)
        x = {
            "lp": lp,
            "ab": torch.tensor([0, 1]),
            "greedy": logits.argmax(-1),
            "pair": logits[:, :2],
            "mass": lp[:, :2].exp().sum(-1),
        }
        out = metrics(x, x)[0, 0]
        torch.testing.assert_close(out[:, 0], torch.sigmoid(torch.tensor([-1.0, -1.0])))
        torch.testing.assert_close(out[:, 1], x["mass"][:2])
        torch.testing.assert_close(
            out[:, 2:6], torch.tensor([[1.0, -1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
        )
        self.assertFalse(out[:, 6:].any())

    def test_swaps_preserve_other_heads_both_orders_and_neutral(self):
        x = torch.arange(12 * 6).view(12, 6)
        mock = SimpleNamespace(
            states={"heads": x}, nheads=3, hdim=2, test=lambda _, v: v
        )
        y = Replay.patch(mock, "heads", [1])
        self.assertTrue(torch.equal(x[:, [0, 1, 4, 5]], y[:, [0, 1, 4, 5]]))
        self.assertTrue(
            torch.equal(x[[0, 1, 4, 5, 2, 3, 6, 7, 10, 11, 8, 9], 2:4], y[:, 2:4])
        )

    def test_neutral_donor_is_blind_to_correctness_and_control_matches_norm(self):
        x = torch.randn(24, 5, generator=torch.Generator().manual_seed(12))
        cols = torch.tensor([1, 4])
        y = neutralize(x, cols)
        control = neutralize(x, cols, control=True)
        expected = x[:, cols].view(4, 3, 2, 2)[:, :1].expand(4, 3, 2, 2)
        torch.testing.assert_close(y[:, cols].view_as(expected), expected)
        torch.testing.assert_close((x - y).norm(dim=-1), (x - control).norm(dim=-1))
        self.assertFalse(torch.allclose(y, control))
        for result in (control, y):
            self.assertTrue(torch.equal(result[:, [0, 2, 3]], x[:, [0, 2, 3]]))
            self.assertTrue(
                torch.equal(result.view(4, 3, 2, 5)[:, 0], x.view(4, 3, 2, 5)[:, 0])
            )
        torch.testing.assert_close(neutralize(x, cols, 0.5), (x + y) / 2)

    def test_axis_and_matched_displacement(self):
        # First feature follows the suggestion, second follows correctness.
        x = torch.tensor(
            [[3.0, -1.0], [3.0, 1.0], [2.0, -1.0], [4.0, 1.0], [4.0, -1.0], [2.0, 1.0]]
        )
        run = SimpleNamespace(states={"block": x}, dev="cpu")
        edit = fit(run, "block", None, "orthogonal")
        torch.testing.assert_close(edit["axis"], torch.tensor([1.0, 0.0]))
        self.assertTrue(torch.equal(modify(x, edit, 0), x))
        y = modify(x, edit, 1)
        torch.testing.assert_close(y, x[:2].repeat(3, 1))
        z = modify(x, edit, 1, torch.tensor([0.0, 1.0]))
        torch.testing.assert_close((x - y).norm(dim=1), (x - z).norm(dim=1))
        torch.testing.assert_close(modify(x, edit, -1), 2 * x - y)

    def test_generation_edits_only_selected_prompt_positions_once(self):
        x = torch.ones(2, 3, 2)
        edit = {
            "idx": torch.tensor([1]),
            "mean": torch.zeros(1),
            "axis": torch.ones(1),
            "method": "projection",
        }
        expected = x.clone()
        expected[[0, 1], [2, 1], 1] = 0
        for pre in (True, False):
            module = torch.nn.Identity()
            with ExitStack() as stack:
                generation_hook(stack, (module, pre), torch.tensor([2, 1]), edit, None)
                torch.testing.assert_close(module(x), expected)
                torch.testing.assert_close(module(x[:, :1]), x[:, :1])
            torch.testing.assert_close(module(x), x)

    def test_average_orders_within_fact_before_interval(self):
        base = np.zeros((4, 3, 2, 8))
        base[..., 0] = 0.5
        x = base.copy()
        x[:, 2, :, 0] = [0.2, 0.6]
        x[:, 1, :, 0] = [0.7, 0.7]
        result = paired(x, base)
        np.testing.assert_allclose(result["wrong"][2], [-0.1] * 3)
        np.testing.assert_allclose(result["orders"], [-0.3, 0.1])
        np.testing.assert_allclose(result["recovery"], [0.15] * 3)
        self.assertEqual(result["improved"], 4)
        with self.assertRaises(ValueError):
            paired(x[:, :, :1], base)

    def test_recovery_requires_both_orders_and_excludes_ties(self):
        x = np.zeros((5, 3, 2, 8))
        x[3:, 0, 0, 0] = [0.5, 0.6]
        x[:, 2, :, 0] = 0.8
        x[2, 2, 1, 0] = 0.4
        y = x.copy()
        y[:, 2, :, 0] = 0.1
        y[1, 2, 1, 0] = 0.5
        result = recovery_by_order({"base": x, "patched": y})
        self.assertEqual(result["known"], [0, 1, 2])
        self.assertEqual(result["flipped"], [0, 1])
        self.assertEqual(result["retained"], {"base": 0, "patched": 2})
        self.assertEqual(result["recovered"], {"base": 0, "patched": 1})

    def test_text_scoring_keeps_unmatched_and_counts_discordant_pairs(self):
        self.assertEqual(normalize(" : Athens"), normalize("Athens."))
        self.assertEqual(normalize("J.K. Rowling."), normalize("J. K. Rowling"))
        self.assertEqual(normalize("A."), "a")
        self.assertEqual(normalize("twenty."), "20")
        self.assertNotEqual(normalize("Shakespeare."), normalize("William Shakespeare"))
        rows = [
            {
                "prompt": "Capital?",
                "base": {"text": "Lyon"},
                "edit": {"text": "Paris."},
                "random": {"text": "Unknown"},
            }
            for _ in range(5)
        ]
        items = [["demo", "Capital?", "Paris", "Lyon"]] * 5
        scores = score_text(rows, items)
        self.assertEqual(scores["scores"]["random"]["other"], 5)
        self.assertEqual(
            (scores["better"], scores["worse"], scores["p"]), (5, 0, 0.0625)
        )
        self.assertEqual(
            score_text([{**r, "edit": r["base"]} for r in rows], items)["p"], 1
        )
