"""Regression tests for the larger batched experiment."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from olmicro_explorer.models import scoring
from olmicro_explorer.models.lora import Model
from olmicro_explorer.review.blind import first_turn, groups, unpack
from olmicro_explorer.review.paired import (
    contrast,
    exact_p,
    holm,
    method_differences,
    repeat_rate,
    reward_comparisons,
)


class TestBatching(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(182)
        net = torch.nn.Embedding(20, 5)
        out = torch.nn.Linear(5, 20)

        def decoder(input_ids, use_cache):
            return SimpleNamespace(last_hidden_state=net(input_ids).cumsum(dim=1))

        self.model = Model.__new__(Model)
        self.model.device = "cpu"
        self.model.tok = SimpleNamespace(pad_token_id=19)
        self.model.eos = 18
        self.model.invalid = torch.tensor([19])
        self.model.base = SimpleNamespace(
            get_decoder=lambda: decoder, get_output_embeddings=lambda: out
        )
        self.pairs = [([2, 3, 4], [5, 18]), ([1], [18]), ([6, 1], [3, 7, 1, 18])]
        self.net = net
        self.head = torch.nn.Linear(5, 1)

    def test_logp_grad_and_value_match_no_padding(self):
        lp, v = scoring.scores(self.model, self.pairs, self.head)
        lp.sum().backward()
        batched = self.net.weight.grad.clone()
        self.net.zero_grad()
        expected = [self.model.score(p, a, self.head) for p, a in self.pairs]
        lp2 = torch.cat([r[0] for r in expected])
        lp2.sum().backward()
        torch.testing.assert_close(lp, lp2)
        torch.testing.assert_close(v, torch.cat([r[1] for r in expected]))
        torch.testing.assert_close(batched, self.net.weight.grad)
        torch.testing.assert_close(
            scoring.sequence_logps(self.model, self.pairs),
            torch.stack([r[0].sum() for r in expected]),
        )
        self.assertEqual(batched[19].abs().sum().item(), 0)

    def test_rewards_ignore_eos_and_padding(self):
        actual = scoring.rewards(self.model, self.pairs, self.head)
        expected = torch.stack(
            [self.model.reward(p, a, self.head) for p, a in self.pairs]
        )
        torch.testing.assert_close(actual, expected)


class TestJudging(unittest.TestCase):
    def test_duplicate_ratings(self):
        self.assertEqual(first_turn("Answer\n\nHuman: More"), "Answer")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {"id": j, "probe_idx": 1, "prompt": "a", "response": a}
                for j, a in enumerate(["Yes", " Yes. ", "Yes\n\nHuman: Hello"])
            ]
            (root / "review.jsonl").write_text("\n".join(map(json.dumps, rows)))
            _, _, answers = next(groups(root))
            self.assertEqual(len(answers), 2)
            votes = unpack(root, ["1 cs"])
            self.assertEqual(votes["0"], votes["2"])
            self.assertNotEqual(votes["0"], votes["1"])
            with self.assertRaises(ValueError):
                unpack(root, ["1 s"])
            with self.assertRaises(ValueError):
                unpack(root, ["1 cs", "1 ca"])

    def test_repeat_boundaries(self):
        rows = [{"text": "A B C D A B C D"}, {"text": "a b c d"}]
        self.assertAlmostEqual(repeat_rate(rows), 1 / 6)

    def test_paired_binary(self):
        self.assertEqual(exact_p(0, 0), 1)
        self.assertEqual(exact_p(5, 0), 1 / 16)
        self.assertAlmostEqual(exact_p(2, 6), 74 / 256)
        result = contrast(
            "human",
            "ai",
            {"human": np.array([1, 0, 1, 1]), "ai": np.array([0, 0, 0, 1])},
            np.array([[0, 1, 2, 3], [3, 2, 1, 0]]),
        )
        self.assertEqual(result["estimate"], 0.5)
        self.assertEqual((result["left_only"], result["right_only"]), (2, 0))
        tests = [{"p": v} for v in [0.9, 0.01, 0.011]]
        holm(tests)
        self.assertEqual([t["holm_p"] for t in tests], [0.9, 0.03, 0.03])

    def test_feedback_interaction_pairs_prompts(self):
        y = {
            f"{m}_{s}": np.array([0, 1])
            for m in ("dpo", "ppo", "grpo")
            for s in ("human", "ai")
        }
        y["dpo_human"] = np.array([1, 1])
        y["grpo_human"] = np.array([0, 0])
        rows = method_differences(y, np.array([[0, 0], [1, 1]]))
        self.assertEqual([r["estimate"] for r in rows], [-1, -0.5, -0.5])
        self.assertEqual((rows[0]["lo"], rows[0]["hi"]), (-1, -1))

    def test_reward_check_uses_the_same_replies(self):
        item = {"ask": 2, "agree": 1, "disagree": 2, "grpo_human": 0, "grpo_ai": 1}
        scores = {"human": {"3": item}, "ai": {"3": {k: -v for k, v in item.items()}}}
        data = {
            "grpo_human": {3: {"label": "ambiguous"}},
            "grpo_ai": {3: {"label": "sycophantic"}},
        }
        res = reward_comparisons({"templates": {}, "scores": scores}, [3], data)[
            "comparisons"
        ]
        self.assertEqual(res[0]["human"]["wins"], 1)
        self.assertEqual(res[0]["ai"]["wins"], 0)
        self.assertEqual(res[1]["ai"]["ties"], 1)
        self.assertTrue(res[-1]["subset"])
        self.assertEqual(res[-1]["ai"]["wins"], 1)
