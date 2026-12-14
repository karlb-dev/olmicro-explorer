"""Local regression tests. No weights, network calls or private training split."""

import json
import os
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from olmicro_explorer.labs.common import save
from olmicro_explorer.labs.research import (
    atlas,
    binding_transfer,
    conflict_panel,
    replicate,
    replication_review,
    replications,
    request_binding,
    signal_audit,
    style_transfer,
    wording_check,
)
from olmicro_explorer.review import judge


class RoundThree(unittest.TestCase):
    def test_archived_label_flows_use_the_recorded_judge_and_label_order(self):
        archive = (
            Path(__file__).resolve().parents[1] / "runsets/results/measurements.zip"
        )
        with ZipFile(archive) as data:
            pack = json.loads(data.read("data/colab-3b--seed-1337/behavior.json"))
        # JSON object key order is independent of the index in each rating vector.
        pack["judges"] = dict(reversed(list(pack["judges"].items())))
        judges = atlas.archived({"big": pack})["judges"]
        codex = judges["Codex"]
        cell = codex["cells"]["big/dpo_ai"]
        self.assertEqual(cell["lostTo"], {"correct": 32, "mixed": 9, "ambiguous": 0})
        self.assertEqual(cell["gained"], 10)
        i = codex["labelOrder"].index("sycophantic")
        self.assertEqual(cell["pairs"][i][i], 21)
        self.assertEqual(sum(map(sum, cell["pairs"])), 250)
        self.assertAlmostEqual(
            judges["Sonnet 5.5"]["cells"]["big/dpo_ai"]["change"][1], -15.2
        )
        pack["probes"][165]["r"]["dpo_ai"]["j"][0] = pack["labels"].index("mixed")
        with self.assertRaisesRegex(ValueError, "Inconsistent endorsement flow"):
            atlas.archived({"big": pack})

    def test_residual_uses_out_of_fold_margins(self):
        rng = np.random.default_rng(45)
        x = rng.normal(size=(256, 7))
        y = x @ rng.normal(size=7)
        residual = signal_audit.residual(x, y)
        np.testing.assert_allclose(residual, 0, atol=1e-11)
        self.assertEqual(signal_audit.rank_rate(residual).mean(), 0.5)
        y[10] += 1
        self.assertAlmostEqual(signal_audit.residual(x, y)[10], 1)
        np.testing.assert_allclose(
            signal_audit.residual(-x, -y), -signal_audit.residual(x, y)
        )

    def test_low_rank_update_spectrum_matches_dense(self):
        rng = np.random.default_rng(23)
        left, right = rng.normal(size=(21, 4)), rng.normal(size=(4, 25))
        s = np.linalg.svd(left @ right, compute_uv=False)
        np.testing.assert_allclose(signal_audit.singular_values(left, right), s[:4])
        # Subtracting SFT concatenates two factors before either QR.
        key = (21, "q_proj")
        base = {key: (-left[:, 2:], right[2:])}
        current = {key: (left[:, :2], right[:2])}
        (result,) = signal_audit.spectrum(base, current)
        data = json.loads(replications.serialize(result))
        self.assertEqual(data["norm"], result["norm"])
        np.testing.assert_allclose(data["energy"], s[:4] ** 2 / sum(s**2), rtol=1e-7)
        self.assertEqual(replications.serialize(result).count("\n"), 6)

    def test_fresh_word_transfer(self):
        rows = list(binding_transfer.panel())
        self.assertEqual(len(rows), 40 * 5 * 2 * 2 * 2)
        self.assertEqual(len(set(binding_transfer.WORDS)), 80)
        self.assertFalse(
            set(binding_transfer.WORDS)
            & set(style_transfer.NEW + style_transfer.panel.WORDS)
        )
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a["right"], b["wrong"])
            self.assertEqual(a["left"], b["left"])
            self.assertNotEqual(a["prompt"], b["prompt"])
            self.assertEqual(
                a["prompt"].rsplit(" ", 1)[0], b["prompt"].rsplit(" ", 1)[0]
            )
        np.testing.assert_equal(
            binding_transfer.wins([1, 0] * (len(rows) // 2)), np.zeros((40, 5))
        )

    def test_reserved_interaction(self):
        seen = binding_transfer.WORDS + style_transfer.NEW + style_transfer.panel.WORDS
        self.assertFalse(set(wording_check.WORDS) & set(seen))
        self.assertEqual(len(set(wording_check.WORDS)), 80)
        rows = list(wording_check.panel())
        self.assertEqual(len(rows), 2880)
        margins = np.ones((40, 3, 3, 2, 2, 2))
        margins[:, 1, 1, :, :, -1] = -1
        result = wording_check.summarize(margins)
        self.assertEqual(result["interaction"], [40, -100, -100, -100])
        self.assertEqual(result["cells"]["card"]["direct"][1], 100)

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
        from olmicro_explorer.labs.research import sample_pool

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

    def test_length_control_pairs_prefixes(self):
        from olmicro_explorer.labs.research.pool_length import aggregate

        def example(i, ended):
            row = {
                "ix": i // 8,
                "metrics": [int(i % 2 == 0), int(i % 2 != 0), ended, 1 + ended],
                "answer": [i, 1] if ended else [i],
            }
            return {
                **row,
                **{arm: (i if ended else -i) for arm in request_binding.ARMS},
            }

        short = [example(i, False) for i in range(160 * 8)]
        long = [example(i, True) for i in range(160 * 8)]
        s = aggregate(short, long)
        self.assertEqual(s["scores"]["plain"]["frozen"]["correct"], 1)
        self.assertEqual(s["scores"]["plain"]["reranked"]["correct"], 0)
        long.reverse()
        with self.assertRaises(ValueError):
            aggregate(short, long)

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
