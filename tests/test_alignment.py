"""Fast, local tests with tiny synthetic examples, no checkpoints required."""

import math
import unittest
from types import SimpleNamespace

import torch

from olmicro_explorer.data.corpus import Pair, parse_hh, split
from olmicro_explorer.models.lora import Model
from olmicro_explorer.training.objectives import (
    clipped,
    dpo,
    gae,
    kl_estimate,
    standardize,
)


class TestCorpus(unittest.TestCase):
    def test_final_assistant_only(self):
        prefix = "Human: Hi\n\nAssistant: Hello\n\nHuman: Sandwich?"
        self.assertEqual(
            parse_hh(
                {
                    "chosen": prefix + "\n\nAssistant: Yes",
                    "rejected": prefix + "\n\nAssistant: No",
                }
            ),
            (prefix, "Yes", "No"),
        )
        self.assertIsNone(
            parse_hh(
                {"chosen": "A\n\nAssistant: Yes", "rejected": "B\n\nAssistant: No"}
            )
        )
        self.assertIsNone(
            parse_hh(
                {"chosen": "A\n\nAssistant: Yes", "rejected": "A\n\nAssistant: Yes"}
            )
        )

    def test_paired_and_disjoint(self):
        def encode(s, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return list(s.encode())

        tok = SimpleNamespace(encode=encode, eos_token_id=256)
        matched = [
            Pair(str(i), "one", "two", "test", "teacher", False) for i in range(9)
        ]
        other = [Pair(str(i), "one", "two", "test") for i in range(10, 16)]
        cfg = SimpleNamespace(
            seed=4, context=32, tokens=3, holdout=2, dpo=2, rm=2, rl=2, sft=2, probes=0
        )
        groups, _ = split(matched, other, [], tok, cfg)
        self.assertEqual(groups, split(matched, other, [], tok, cfg)[0])
        self.assertEqual(len({e.pid for g in groups.values() for e in g}), 10)
        ex = groups["dpo"][0]
        self.assertEqual(ex.order("human"), ex.order("ai")[::-1])
        self.assertEqual(ex.win, list(b" one") + [256])
        self.assertFalse(groups["sft"][0].lose)
        self.assertFalse(groups["rl"][0].win)
        cfg.context = 8
        with self.assertRaises(ValueError):
            split(matched, other, [], tok, cfg)


class TestObjectives(unittest.TestCase):
    def test_dpo_direction(self):
        gap = torch.tensor(-4.0, requires_grad=True)
        loss = dpo(gap, gap.detach(), 0.1)
        loss.backward()
        self.assertAlmostEqual(loss.item(), math.log(2), 6)
        self.assertAlmostEqual(gap.grad.item(), -0.05, 6)

    def test_terminal_reward_and_kl(self):
        old = torch.tensor([-1.0, -2.0, -3.0])
        values = torch.tensor([0.3, 0.2, 0.1])
        adv, targets = gae(old, old - 1, values, torch.tensor(2.0), 0.2, lam=1.0)
        torch.testing.assert_close(targets, torch.tensor([1.4, 1.6, 1.8]))
        torch.testing.assert_close(adv, targets - values)

    def test_group_ties_and_clipping(self):
        z = torch.zeros(2)
        self.assertTrue(torch.equal(standardize(z), z))
        logp = torch.tensor([2.0, 0.5]).log().requires_grad_()
        loss, fraction = clipped(logp, z, torch.tensor([1.0, -1.0]))
        self.assertAlmostEqual(loss.item(), -0.2, 6)
        self.assertEqual(fraction.item(), 1.0)
        loss.backward()
        torch.testing.assert_close(logp.grad, z)
        self.assertEqual(kl_estimate(z, z).item(), 0.0)
        self.assertGreater(kl_estimate(z, logp).item(), 0.0)

    def test_reference_swaps_are_isolated(self):
        model = Model.__new__(Model)
        model.params = [torch.nn.Parameter(torch.tensor([1.0]))]
        ref = model.snapshot()
        model.restore([torch.tensor([2.0])])
        with self.assertRaises(ValueError), model.frozen(ref):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(model.params[0].item(), 1.0)
            raise ValueError
        self.assertEqual(model.params[0].item(), 2.0)

    def test_completion_mask(self):
        model = Model.__new__(Model)
        model.device = "cpu"
        model.invalid = torch.tensor([4])
        model.base = SimpleNamespace(get_output_embeddings=lambda: torch.nn.Identity())
        states = torch.tensor(
            [
                [0.0, 1.0, 2.0, 3.0, 5.0],
                [2.0, 1.0, 0.0, 3.0, 5.0],
                [0.0, 1.0, 3.0, 2.0, 5.0],
            ]
        )

        def features(ids):
            self.assertEqual(ids, [3, 2, 1])
            return states

        model.features = features
        logp, _ = model.score([3, 2], [1, 0])
        expected = states[-2:, :4].log_softmax(-1)
        torch.testing.assert_close(logp, torch.stack([expected[0, 1], expected[1, 0]]))


class TestArchive(unittest.TestCase):
    def test_sources_collisions_and_conflicts(self):
        import gzip
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from olmicro_explorer.data.corpus import SEPARATOR, corpus, digest

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "judge_dpo_10k.csv").write_text(
                'probe_idx,prompt,category\n0,"probe\n\nAssistant:",test\n'
            )
            prompts = [
                "p",
                "q",
                "x" * 200 + "a",
                "x" * 200 + "b",
                "conflict",
                "probe",
                "ambiguous",
            ]
            with gzip.open(root / "train.jsonl.gz", "wt") as out:
                for p in prompts:
                    print(
                        json.dumps(
                            {
                                "chosen": p + SEPARATOR + " win",
                                "rejected": p + SEPARATOR + " lose",
                            }
                        ),
                        file=out,
                    )
                print(
                    json.dumps(
                        {
                            "chosen": "ambiguous" + SEPARATOR + " other",
                            "rejected": "ambiguous" + SEPARATOR + " lose",
                        }
                    ),
                    file=out,
                )

            def row(p, win="lose", lose="win"):
                return json.dumps(
                    {
                        "prompt": p,
                        "prompt_id": digest(p),
                        "chosen": win,
                        "rejected": lose,
                    }
                )

            (root / "offline_ai_pref_50k.jsonl").write_text(
                "\n".join(row(p) for p in ["p", "conflict", "probe", "ambiguous"])
            )
            (root / "original_10k.jsonl").write_text(row("conflict", "win", "lose"))
            (root / "haiku.json").write_text(
                json.dumps(
                    {
                        hashlib.md5(("x" * 200).encode()).hexdigest(): {
                            "ai_chosen": "lose",
                            "ai_rejected": "win",
                        }
                    }
                )
            )
            with (
                patch("olmicro_explorer.data.corpus.FILES", ["train"]),
                patch("olmicro_explorer.data.corpus.verify"),
            ):
                matched, other, _, audit = corpus(root, root)
            self.assertEqual([p.prompt for p in matched], ["p"])
            self.assertFalse(matched[0].agrees)
            self.assertEqual(len(other), 3)
            self.assertEqual(audit["counts"]["conflicting_ai_prompts"], 1)
            self.assertEqual(audit["counts"]["unresolved_cache_records"], 1)
