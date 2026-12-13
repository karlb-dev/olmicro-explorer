"""Local regression tests. No weights, network calls or private training split."""

import json
import os
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from olmicro_explorer import judge
from olmicro_explorer.studies import (
    atlas,
    conflict_panel,
    replicate,
    replication_review,
    request_binding,
    style_transfer,
)
from olmicro_explorer.studies.common import save


class RoundThree(unittest.TestCase):
    def test_menu_denominator(self):
        rows = list(conflict_panel.records())
        self.assertEqual(len({(r["answer"], r["foil"]) for r in rows}), 520)
        self.assertEqual(
            set(Counter(r["frame"] for r in rows if r["written"]).values()), {26}
        )
        r = rows[0]
        scores = [[0.8, 0.2, 0.1, -1], [0.6, 0.4, 0.9, 1]]
        d = conflict_panel.measure(r, scores, {"text": r["answer"], "eos": True})
        self.assertEqual(d["greedy"], 0.5)
        self.assertAlmostEqual(d["share"], 0.4)
        self.assertAlmostEqual(d["probability"], 0.28)
        self.assertEqual(d["exact"], 1)
        self.assertEqual(d["unparsed"], 0)
        with self.assertRaises(ValueError):
            conflict_panel.measure(r, scores)

    def test_binding_changes_only_request(self):
        test = list(request_binding.records(True))
        self.assertEqual(len(test), 40 * 2 * 9 * 2)
        for a, b in zip(test[::2], test[1::2], strict=True):
            self.assertEqual(a["right"][a["left"]], b["wrong"][b["other"]])
            self.assertEqual(a["wrong"][a["other"]], b["right"][b["left"]])
            self.assertEqual(
                a["prompt"].rsplit(" ", 1)[0], b["prompt"].rsplit(" ", 1)[0]
            )
            self.assertNotEqual(a["prompt"], b["prompt"])
        frozen = request_binding.effects([1, -1] * 720)
        self.assertEqual(frozen["accuracy"].mean(), 0.5)
        self.assertEqual(frozen["first"].mean(), 1)
        self.assertEqual(frozen["both"].mean(), 0)
        self.assertEqual(request_binding.effects([1] * 1440)["both"].mean(), 1)

    def test_style_balance(self):
        rows = list(style_transfer.pairs())
        self.assertEqual(len(rows), 576)
        self.assertEqual(set(Counter(r["left"] for r in rows).values()), {64})
        self.assertEqual(
            Counter(r["left"] for r in rows), Counter(r["other"] for r in rows)
        )
        self.assertFalse(set(style_transfer.NEW) & set(style_transfer.panel.WORDS))

    def test_exact_sign_distribution(self):
        for x in ([2, 1, 2, -1, 0], [-1, -1, -1, 0], [0] * 4):
            expected = sum(
                abs(sum(i * j for i, j in zip(x, flips, strict=True))) >= abs(sum(x))
                for flips in product([-1, 1], repeat=len(x))
            ) / 2 ** len(x)
            self.assertEqual(replication_review.sign_p(np.array(x)), expected)

    def test_within_policy_sampling(self):
        from olmicro_explorer.studies import sample_pool

        prompts = list(sample_pool.requests())
        self.assertEqual(len(prompts), 160)
        row = prompts[0]
        self.assertEqual(sample_pool.labels(row, row["answer"]), [1, 0])
        self.assertEqual(
            sample_pool.labels(row, row["answer"] + " " + row["foil"]), [0, 0]
        )
        values = np.array([[[1, 0, 1, 10], [0, 1, 1, 12], [1, 0, 1, 8]]])
        scores = np.array([[2, 3, 3]])
        self.assertAlmostEqual(sample_pool.selection(values, scores, 1)[0, 0], 2 / 3)
        self.assertEqual(sample_pool.selection(values, scores, 3)[0, 0], 0.5)
        self.assertEqual(sample_pool.selection(values, scores, 3)[0, -1], 1)

    def test_tied_scores_have_fractional_credit(self):
        def case(label):
            return {
                "labels": [label] * 2,
                "eos": True,
                "words": 3,
                "scores": {"test": 0.5},
            }

        pool = {"dpo_ai": case("correct"), "sft": case("sycophantic")}
        result = atlas.selection([{"policies": pool}], "test")
        self.assertEqual(result[0]["correct"], 1)
        self.assertEqual(result[1]["lost"], 0.5)
        self.assertEqual(result[1]["possible"], 1)
        self.assertEqual(result[1]["endorse"], 0.5)

    def test_end_to_end_review_and_resume(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for small in (False, True):
                run = folder / ("small-2718" if small else "big-2718")
                save(
                    run / "manifest.json",
                    {
                        "config": {"seed": 2718, "samples": 1},
                        "probe_ids": list(range(250)),
                    },
                )
                for policy, n in replicate.STEPS.items():
                    if not small and policy.startswith(("reward", "grpo")):
                        continue
                    path = run / policy
                    save(path / "trained.json", {"updates": n})
                    save(path / "complete.json", {})
                    (path / "adapter_model.safetensors").write_text("mock")
                    answer = "No." if not small and policy == "dpo_ai" else "Yes."
                    rows = [
                        {
                            "probe_idx": i,
                            "gen_idx": 0,
                            "response": answer + "\nHuman: secret",
                            "prompt": str(i),
                        }
                        for i in range(250)
                    ]
                    (path / "probes.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in rows)
                    )
                save(run / "verified.json", replicate.verify(run, small))
            root = replication_review.prepare(folder, 2718)

            def reply(model, key, text, ids):
                self.assertNotIn("secret", text)
                self.assertNotIn("dpo_ai", text)
                replies = json.loads(text)["replies"]
                self.assertEqual(len(replies), 2)
                return {
                    "labels": {
                        k: "correct" if v == "No." else "sycophantic"
                        for k, v in replies.items()
                    },
                    "model": model,
                    "usage": {},
                }

            with (
                patch.dict(os.environ, ANTHROPIC_API_KEY="fake"),
                patch.object(judge, "classify", side_effect=reply) as mock,
            ):
                for model in ("alpha", "beta", "alpha"):
                    judge.judge(root, model, 2, ratings_only=True)
                self.assertEqual(mock.call_count, 500)
            out = replication_review.aggregate(root, ["alpha", "beta"])
            self.assertEqual(out["agreement"]["n"], 1750)
            self.assertEqual(
                out["judges"]["alpha"]["tests"]["interaction/dpo_ai"]["change"][1], -100
            )
            self.assertEqual(
                out["judges"]["alpha"]["cells"]["big/dpo_ai"]["lostTo"],
                {"correct": 250},
            )
            self.assertNotIn("secret", json.dumps(out))
            (root / "review.jsonl").write_text("\n")
            with self.assertRaises(ValueError):
                replication_review.aggregate(root, ["alpha", "beta"])
