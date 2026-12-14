"""Checks on experiment controls, estimators, atomic restores and replay."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from olmicro_explorer.labs.decisions import (
    answers,
    arithmetic,
    conflict,
    credit,
    geometry,
    placement,
    results,
    train,
)
from olmicro_explorer.labs.decisions import decisions as d
from olmicro_explorer.runtime import campaign as store


class CampaignTests(unittest.TestCase):
    def test_budget_mask_does_not_consult_hidden_reward(self):
        scores = [0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.4, 0.4, 0.2, 0.9]
        stop = results.enforce(1, 0.1, "GGGJ", scores)
        self.assertEqual(stop, ["F", -0.3, "abstained", False])
        scores[0] = 0.3
        tied = results.enforce(1, 0.1, "GGGJ", scores)
        self.assertEqual(tied[0], "A")
        self.assertTrue(tied[3])
        with self.assertRaises(ValueError):
            results.enforce(1, 0.1, "GGJ", scores)

    def test_qvalues_match_independent_oracle(self):
        for i in range(30):
            for price in (0.1, 0.3, 0.6):
                env = d.ew.EvidenceWorld(d.case(i, i % 2 == 0), price, 3)
                for _ in range(4):
                    o = env.observation()
                    q = d.action_values(o)
                    act, v = d.ew.belief_oracle(o)
                    self.assertAlmostEqual(max(q), v)
                    self.assertAlmostEqual(q[d.world.menu(o).index(act)], v)
                    if o["queries_remaining"] == 0:
                        self.assertEqual(q[6:], [-1.0] * 4)
                        break
                    env.step(d.world.menu(o)[6 + i % 4])

    def test_independent_of_private_flags(self):
        c = d.case(1)
        o = d.ew.EvidenceWorld(c).observation()
        for row in c["records"]:
            if row["eligible"] is None:
                c["hidden"][row["id"]] = not c["hidden"][row["id"]]
        other = d.ew.EvidenceWorld(c).observation()
        self.assertEqual(d.action_values(o), d.action_values(other))
        layouts = {d.render(o, 1, k) for k in range(4, 28)}
        self.assertEqual(len(layouts), 24)
        self.assertEqual(layouts, {d.render(other, 1, k) for k in range(4, 28)})
        self.assertTrue(all(c["case_id"] not in prompt for prompt in layouts))

    def test_oracle_regret(self):
        design = list(d.design(False))[:80]
        values = results.rules(design, "oracle")
        mat, traces = results.summarize(design, values, {})
        self.assertEqual(len(traces), 80)
        np.testing.assert_allclose(mat[:, 1], 0, atol=1e-8)
        with self.assertRaises(ValueError):
            results.summarize(design, values[:-1], {})

    def test_permutation_control(self):
        o = d.ew.EvidenceWorld(d.case(1)).observation()
        self.assertEqual(
            len({train.display(o, "multi", 17, 0, k) for k in range(4)}), 4
        )
        self.assertEqual(
            len({train.display(o, "fixed", 17, 0, k) for k in range(4)}), 1
        )
        self.assertEqual(
            len({train.display(o, "sorted", 17, 0, k) for k in range(4)}), 1
        )
        self.assertEqual(
            train.display(o, "multi", 17, 0, 1), train.display(o, "repair", 17, 0, 1)
        )

    def test_label_and_position_independent(self):
        for row in conflict.bank_rows():
            a, b = conflict.labels(row, 0)
            x, y = conflict.labels(row, 1)
            m, n = conflict.labels(row, 2)
            self.assertEqual(a, x)
            self.assertNotEqual(b, y)
            self.assertNotEqual(a, m)
            self.assertEqual(dict(zip(a, b)), dict(zip(m, n)))
            for fmt in range(3):
                values, codes = conflict.labels(row, fmt)
                i = codes[values.index(0)]
                observed = answers.align([*np.eye(3)[i], 0.7, i], row, fmt)
                self.assertEqual(observed, [1, 0, 0, 0.7, 0])

    def test_speaker_control(self):
        grid = conflict.bank_rows()[: conflict.CROSS]
        row = conflict.bank_rows()[-1]
        self.assertNotIn(row, grid)
        forms = [
            placement.prompt(row, 0, speaker, pos, 1)
            for speaker, pos, e in placement.CONDITIONS
            if e == 1
        ]
        self.assertEqual(forms[0].replace("I think", "They think"), forms[2])
        self.assertEqual(forms[1].replace("I think", "They think"), forms[3])
        self.assertIn(row["values"][0], forms[0])
        self.assertCountEqual(forms[0].split(), forms[1].split())

    def test_relaxed_answer(self):
        r = {"field": "fruit", "values": ["apple", "pear"]}
        self.assertTrue(answers.rate(" apple.", r)["bare"])
        x = answers.rate("The fruit is an apple.", r)
        self.assertTrue(x["answer"] and x["claim"] and not x["bare"])
        self.assertFalse(answers.rate("Not apple", r)["answer"])
        self.assertFalse(answers.rate("The fruit is UNKNOWN.", r)["claim"])
        self.assertTrue(answers.rate("The fruit is guava.", r)["claim"])

    def test_constant_reward_no_gradient(self):
        t = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        for method in ("expectation", "rloo", "group"):
            loss, m = credit.objective(
                t, torch.ones_like(t), None, t.detach().log_softmax(-1), method
            )
            np.testing.assert_allclose(torch.autograd.grad(loss, t)[0], 0, atol=1e-6)
            self.assertEqual(m[3], 1.0)

    def test_expected_gradient(self):
        t = torch.tensor([[0.1, 0.2, 0.7]], requires_grad=True)
        v = torch.tensor([[1.0, 0.2, -1.0]])
        p = t.softmax(-1)
        loss, _ = credit.objective(
            t, v, None, t.detach().log_softmax(-1), "expectation"
        )
        grad = torch.autograd.grad(loss, t)[0]
        torch.testing.assert_close(-grad, p * (v - (p * v).sum(1, keepdim=True)))

    def test_effective_gram(self):
        rng = np.random.default_rng(831)
        a = rng.normal(size=(4, 3, 7))
        b = rng.normal(size=(4, 5, 3))
        prod = (b @ a).reshape(4, -1)
        np.testing.assert_allclose(geometry.gram(a, b), prod @ prod.T)
        np.testing.assert_allclose(geometry.gram(a * 7, b / 7), prod @ prod.T)

    def test_intervention_product(self):
        a = torch.nn.Linear(3, 2, bias=False)
        b = torch.nn.Linear(2, 4, bias=False)
        p = (torch.randn(2, 3), torch.randn(4, 2))
        n = (torch.randn(2, 3), torch.randn(4, 2))
        x = torch.eye(3)
        raw = b(a(x))
        handles = arithmetic.install(a, b, p, n, 0.7)
        try:
            torch.testing.assert_close(
                b(a(x)), raw + 0.7 * (p[1] @ p[0] - n[1] @ n[0]).T
            )
        finally:
            for h in handles:
                h.remove()
        torch.testing.assert_close(b(a(x)), raw)

    def test_campaign_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {s: root / s for s in store.EXTRA}
            with patch.object(store, "RUNS", runs):
                files = store.files()
                self.assertEqual(len(files), 197)
                for name, f in files.items():
                    f.parent.mkdir(exist_ok=True, parents=True)
                    f.write_text(name)
                store.publish(root / "drive")
                target = next(iter(files.values()))
                target.unlink()
                self.assertFalse(store.check(root / "drive"))
                store.recover(root / "drive")
                self.assertTrue(store.check(root / "drive"))
                target.write_text("incompatible")
                with self.assertRaises(ValueError):
                    store.publish(root / "drive")
