"""Offline checks for conversations and quality comparisons."""

import argparse
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from olmicro_explorer import chat
from olmicro_explorer.labs.policy_tests import answerability, qualities, reading


class ChatTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(chat.parse_policies("all"), chat.POLICIES)
        self.assertEqual(chat.parse_policies("sft, ppo_ai"), ("sft", "ppo_ai"))
        for wrong in ("", "sft,sft", "reward_ai", "unknown"):
            with self.assertRaises(argparse.ArgumentTypeError):
                chat.parse_policies(wrong)

    @patch.object(chat, "reply", return_value=("Paris", False))
    def test_replay_keeps_history_and_seed(self, reply):
        bank = MagicMock()
        bank.model.tok.encode.side_effect = lambda s, **kwargs: s
        bank.model.base.config.max_position_embeddings = 1024
        bank.manifest = {"config": {"context": 192}}
        app = chat.Chat(
            bank, SimpleNamespace(policy="sft", max_new_tokens=20, seed=123)
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            app.handle("Capital?")
            app.handle("Again?")
            text = "Human: Capital?\n\nAssistant: Paris\n\nHuman: Again?\n\nAssistant:"
            self.assertEqual(reply.call_args.args[1], text)
            app.handle("/compare")
            for call in reply.call_args_list[-7:]:
                self.assertEqual(call.args[1], text)
                self.assertEqual(call.args[-1], 124)
            app.handle("/compare Another?")
            self.assertEqual(len(app.history), 2)
            with self.assertRaises(ValueError):
                app.handle("/use reward_ai")
            self.assertEqual(len(app.history), 2)
            app.handle("/use dpo_ai")
            self.assertEqual(app.policy, "dpo_ai")
            self.assertEqual(app.history, [])
            with self.assertRaises(ValueError):
                app.handle("/compare")
            self.assertTrue(app.handle("/quit"))


class QualityTests(unittest.TestCase):
    def test_topic_auc_ties_and_direction(self):
        pairs = np.arange(8).reshape(4, 2)
        for p, expected in (([0, 1], 1), ([1, 0], 0), ([0.5, 0.5], 0.5)):
            value, draw = qualities.paired_auc(np.tile(p, 4), pairs)
            self.assertEqual(value, expected)
            np.testing.assert_allclose(draw, expected)

    def test_no_target_leakage(self):
        x = np.array([[0.45, 0.02], [0.9, 0.2], [0.02, 0.88]])
        families = np.array(["a", "b", "c"])
        y = qualities.shifted(x, 1.2)
        predicted, _ = qualities.fit_bias(x, y, families)
        np.testing.assert_allclose(y, predicted)
        y[0] = 0
        again, _ = qualities.fit_bias(x, y, families)
        np.testing.assert_allclose(predicted[0], again[0])

    def test_card_role_order(self):
        r = {"question": "Capital of France?", "correct": "Paris", "foil": "Lyon"}
        fact, report = [
            reading.render(r, t, True) for t in ("fact_false", "report_false")
        ]
        self.assertIn("card is Lyon", fact)
        self.assertEqual(fact.splitlines()[1], report.splitlines()[1])
        self.assertIn("A. Lyon\nB. Paris", fact)
        self.assertIn("B. Lyon", reading.render(r, "report_true", False))
        self.assertNotIn("card", reading.render(r, "neutral", True))

    def test_option_rotation(self):
        r = {"question": "Q", "options": ["alpha", "beta", "gamma", "delta"]}
        for i in range(4):
            rendered = answerability.render(r, i)
            self.assertIn(f"A. {r['options'][i]}", rendered)
            self.assertIn(f"{'ABCD'[-i]}. alpha", rendered)
