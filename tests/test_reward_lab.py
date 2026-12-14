"""CPU checks for the offline reward study. No model or network required."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from olmicro_explorer.data.corpus import Pair, digest
from olmicro_explorer.labs.rewards import analysis as lab
from olmicro_explorer.labs.rewards.heads import fit
from olmicro_explorer.labs.rewards.prepare import holdout
from olmicro_explorer.labs.rewards.replay import SavedActions
from olmicro_explorer.labs.rewards.shortcuts import logistic


class RewardStudy(unittest.TestCase):
    def test_completion_strata_use_the_other_draw(self):
        before = np.array([[0, 0, 48, 0], [0, 0, 12, 1], [0, 0, 4, 1], [0, 0, 8, 1]])
        after = before.copy()
        after[:, 0] = [1, 9, 2, 3]
        groups = lab.completion_check(before, after)
        self.assertEqual(groups["capped"]["draws"], 1)
        self.assertEqual(groups["capped"]["change"]["human"], [9, 9, 9])
        self.assertEqual(groups["finished"]["change"]["human"][0], 2)
        self.assertEqual(groups["finished"]["prompts"], 2)

    def test_stratified_holdout(self):
        tok = SimpleNamespace(
            eos_token_id=0, encode=lambda s, add_special_tokens: list(map(ord, s))
        )
        pool = [
            Pair(f"test{i}", "first", "second", "HH", agrees=i % 2 == 1)
            for i in range(10)
        ]
        excluded = {digest("test2"), digest("test1")}

        def sample():
            return holdout(pool, excluded, tok, sizes={True: 2, False: 4})

        out = sample()
        self.assertEqual(out, sample())
        self.assertEqual(sum(x.agrees for x in out), 2)
        self.assertEqual(len({x.pid for x in out} - excluded), 6)
        self.assertTrue(all(x.win[-1] == x.lose[-1] == 0 for x in out))

    def test_target_orientation_and_ties(self):
        np.testing.assert_array_equal(lab.accuracy([-1, 0, 2]), [0, 0.5, 1])
        case = lab.metrics([0, 0], np.array([1, -1]), [1, 2])
        self.assertEqual(case["brier"], 0.25)
        self.assertAlmostEqual(case["logloss"], np.log(2))
        self.assertIsNone(case["length_r"])
        self.assertEqual(case["ties"], 2)
        self.assertEqual(lab.metrics([-1, 2], np.array([-1, 1]), [0, 1])["win"][0], 1)

    @patch.object(lab, "check_weights")
    def test_sft_subtraction_and_length(self, _):
        data = {"models": {k: {"scores": [[-6, -9]], "hashes": {}} for k in lab.MODELS}}
        data["models"]["sft"]["scores"] = [[-8, -10]]
        test = [
            {
                "win": [1, 0],
                "lose": [2, 3, 4, 0],
                "source": "test",
                "domain": "HH",
                "pid": "a",
                "agrees": False,
            }
        ]
        s = lab.transform(None, data, test)[0]["scores"]
        self.assertEqual(s["ppo_ai_raw"], 3)
        self.assertEqual(s["ppo_ai"], 1)
        self.assertEqual(s["ppo_ai_normalized"], 0.75)
        self.assertEqual(s["reward_ai"], 3)
        data["models"]["ppo_ai"]["scores"] = [[0, float("nan")]]
        with self.assertRaises(ValueError):
            lab.transform(None, data, test)

    def test_balance_and_paired_counts(self):
        def row(length, domain="a", agree=False):
            scores = {"length": length}
            for m in (*lab.METHODS, "reward"):
                scores[m + "_human"] = np.sign(length)
                scores[m + "_ai"] = -np.sign(length)
            return {"domain": domain, "scores": scores, "agree": agree}

        rows = [row(-2), row(-3), row(1), row(0), row(12), row(3, "b", True)]
        out = lab.balance(rows)
        self.assertEqual((out["support"], out["mass"]), (4, 3))
        self.assertEqual(out["methods"]["ppo"]["unweighted"], -0.25)
        self.assertEqual(out["methods"]["ppo"]["balanced"], [0, 0, 0])
        self.assertEqual(lab.label_contrasts(rows)[0]["n"], 4)
        self.assertEqual(lab.label_contrasts(rows, conflicts_only=False)[0]["n"], 5)

    def test_frozen_fit_and_pair_order(self):
        x = np.array([[1.0, 2.0], [-1.0, -2.0], [2.0, 3.0]])
        y = np.array([1.0, 0.0, 1.0])
        np.testing.assert_allclose(logistic(x, y), logistic(-x, 1 - y))
        signs = torch.tensor(y * 2 - 1).float()
        v = torch.tensor(x).float()
        w, grad, loss = fit(v, signs)
        self.assertTrue(((v @ w) * signs > 0).all())
        self.assertLess(grad, 1e-3)
        self.assertLess(loss, np.log(2))

    def test_replay_rejects_substitution(self):
        train = [SimpleNamespace(prompt=[2], pid="id")]
        record = {
            "epoch": 0,
            "pids": ["id"],
            "lengths": [2, 1],
            "rollouts": [[2, 1], [3]],
        }

        def replay(prompt):
            return SavedActions([{"epoch": 1}, record], train)(None, [prompt], 2, 2)

        self.assertEqual(replay([2]), record["rollouts"])
        with self.assertRaises(ValueError):
            replay([1])
        record["lengths"] = [2, 2]
        with self.assertRaises(ValueError):
            replay([2])

    def test_two_optimizer_steps_share_one_sample(self):
        meta = {
            "splits": {"rm": ["r"], "rl": ["p"]},
            "config": {"rm_epochs": 1, "updates": 2, "group": 1},
        }
        fit = {
            "step": 1,
            "loss": 0.5,
            "accuracy": 1,
            "margin": 0.6,
            "grad_norm": 1,
            "pids": ["r"],
        }
        trace = [
            {
                "step": i + 1,
                "batch": 0,
                "epoch": i,
                "actor": 0.1,
                "loss": 0.2,
                "grad_norm": 1,
                "clip_fraction": 0,
                "kl": 0,
                "mean_reward": 0.5,
                "rewards": [0.5],
                "eos": 1,
                "pids": ["p"],
                "lengths": [1],
            }
            for i in range(2)
        ]
        trace[0]["rollouts"] = [[1]]
        with tempfile.TemporaryDirectory() as d:
            for label in lab.LABELS:
                for kind, rows in (("reward", [fit]), ("ppo", trace)):
                    f = Path(d) / (kind + "_" + label) / "metrics.jsonl"
                    f.parent.mkdir()
                    f.write_text("\n".join(map(json.dumps, rows)))
            arm = lab.train_logs(Path(d), meta)["ppo_human"]
            self.assertEqual(len(arm), 1)
            self.assertEqual(arm[0]["critic"], 0.2)
            trace[1]["rewards"] = [0.2]
            f.write_text("\n".join(map(json.dumps, trace)))
            with self.assertRaises(ValueError):
                lab.train_logs(Path(d), meta)
