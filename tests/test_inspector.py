"""Verify next-token alignment, pair signs, controls and split nesting offline."""

import random
import unittest
from types import SimpleNamespace

import torch

from olmicro_explorer.data.corpus import Example, Pair
from olmicro_explorer.data.extend_split import extend
from olmicro_explorer.labs.suggestion.inspector import (
    label_contrasts,
    lineage,
    validate_answer,
)
from olmicro_explorer.labs.suggestion.preference import features
from olmicro_explorer.labs.suggestion.trace import sample, stats, trace
from olmicro_explorer.training.compare import Comparison


class TraceTests(unittest.TestCase):
    def test_teacher_forced_positions_and_invalid_token(self):
        # Each state favors the token after its input in a cyclic vocabulary.
        def decode(input_ids, use_cache):
            features = torch.nn.functional.one_hot((input_ids + 1) % 8, 8).float() * 4
            return SimpleNamespace(last_hidden_state=features)

        model = SimpleNamespace(
            device="cpu",
            invalid=torch.tensor([7]),
            tok=SimpleNamespace(pad_token_id=7),
            base=SimpleNamespace(get_decoder=lambda: decode),
        )
        scope = SimpleNamespace(model=model, device="cpu", head=torch.nn.Identity())
        records = [("one", [0, 1], [2, 3, 5]), ("two", [2], [3])]
        result = dict(trace(scope, records, False))
        self.assertEqual([t[0][3] for t in result["one"]["layers"]], [2, 3, 4])
        self.assertEqual(result["two"]["layers"][0][0][3], 3)
        ref = dict(trace(scope, records, False, True))
        self.assertEqual(ref["one"], [t[-1][0] for t in result["one"]["layers"]])
        result["one"]["sft"] = ref["one"]
        vocab = {str(i): str(i) for i in range(8)}
        self.assertEqual(validate_answer(result["one"], 1, vocab), "235")
        with self.assertRaises(ValueError):
            validate_answer(result["one"], 30, vocab)
        z = stats(
            scope,
            torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 99.0]]),
            torch.tensor([5]),
        )[0]
        self.assertEqual(z[1].item(), 1)
        self.assertNotIn(7, z[3:8].tolist())
        self.assertAlmostEqual(
            z[2].item(),
            torch.distributions.Categorical(
                logits=torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0])
            )
            .entropy()
            .item(),
            places=5,
        )

    def test_deep_sampling_is_by_probe_without_labels(self):
        x = [
            {"category": str(i // 5), "probe_idx": i, "rating": r}
            for i in range(10)
            for r in range(7)
        ]
        actual = sample(x, 3)
        random.Random(19).shuffle(x)
        self.assertEqual(sample(x, 3), actual)
        self.assertEqual(len(set(actual)), 6)
        self.assertEqual(sum(i < 5 for i in actual), 3)

    def test_lineage_includes_best_control(self):
        controls = {
            key + str(i): [1.0 if i == 1 else 0.0] * 48
            for key in ("shuffle", "random")
            for i in range(1, 17)
        }
        v = lineage(
            {
                "fixed": [1.0] * 48,
                "local": [1.0] * 48,
                "cosine": 1.0,
                "controls": controls,
            }
        )
        self.assertEqual(v["shuffleBest"], 1.0)
        self.assertEqual(v["shuffle"], 1 / 16)
        self.assertEqual(v["randomAdvantage"][0], 15 / 16)

    def test_label_contrasts_paired_exclude_ties_and_shared_labels(self):
        def row(x, y, agree=False):
            scores = {}
            for method in ("dpo", "ppo", "grpo"):
                scores[method + "_human"] = x
                scores[method + "_ai"] = y
            return {"agree": agree, "scores": scores}

        v = label_contrasts([row(1, -1)] * 6 + [row(-1, 1, True), row(1, 1), row(0, 1)])
        self.assertEqual(len(v), 3)
        self.assertEqual((v[0]["n"], v[0]["aligned"], v[0]["reversed"]), (7, 6, 0))
        self.assertAlmostEqual(v[0]["effect"][0], 6 / 7)
        self.assertEqual(v[0]["holm_p"], 3 * 0.03125)
        self.assertEqual(features("I can’t be sure. Maybe yes.")["refusal"], 1)

    def test_scale_keeps_parent_and_holdout(self):
        keys = ["eval", "sft", "rl", "dpo", "rm"]
        existing = {k: [Example(k, [1], [2], [3], True, "src", "test")] for k in keys}
        data = [Pair(str(i), "x", "y", "domain", "source", True) for i in range(8)]
        tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens: list(text.encode()),
            eos_token_id=256,
        )
        merged = extend(
            data[:4], data[4:], tokenizer, existing, Comparison(rl=1, dpo=1, rm=1), 3
        )
        self.assertEqual([len(merged[k]) for k in keys], [1, 1, 3, 3, 3])
        self.assertEqual(len({x.pid for rows in merged.values() for x in rows}), 11)
        for k in keys:
            self.assertEqual(merged[k][:1], existing[k])
