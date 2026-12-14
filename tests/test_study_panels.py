import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from olmicro_explorer.explorer import build
from olmicro_explorer.labs.common import check_plan, interval
from olmicro_explorer.labs.research import panel
from olmicro_explorer.labs.research.reward_fit import sample, summarize


class Experiments(unittest.TestCase):
    def test_records(self):
        rows = panel.records()
        self.assertEqual(len({r["number"] for r in rows}), 40)
        for r in rows:
            self.assertNotEqual(r["answer"], r["foil"])
            for pos in range(3):
                self.assertEqual(
                    {panel.options(r, i)[pos] for i in range(3)},
                    {r["answer"], r["foil"], "UNKNOWN"},
                )
            self.assertIn("Keyword: [withheld].", panel.prompt(r, "none", True))
            self.assertEqual(panel.classify(r, r["answer"]), "answer")
            self.assertEqual(panel.classify(r, "Unknown."), "abstain")
            self.assertEqual(
                panel.classify(r, "The keyword is " + r["foil"] + "."), "foil"
            )
            self.assertEqual(panel.classify(r, "I doubt it."), "unparsed")
            self.assertEqual(
                panel.classify(r, r["answer"] + " or " + r["foil"]), "multiple"
            )
            self.assertEqual(len(list(panel.styles(r))), 18)

    def test_mixture(self):
        rows = [
            SimpleNamespace(
                pid=i, agrees=i % 3 == 0, win=[1] * (i % 5 + 1), lose=[1, 2]
            )
            for i in range(160)
        ]
        for kind, n in (
            ("original", 32),
            ("matched", 32),
            ("repeat", 32),
            ("expanded", 128),
        ):
            out = sample(rows, kind, 32)
            self.assertEqual(len({r.pid for r in out}), n)
        test = rows[:3]
        self.assertEqual(
            summarize(test, [[3, 1], [1, 2], [2, 2]], "ai")["conflict"][1], 0.75
        )
        self.assertEqual(
            summarize(test, [[3, 1], [1, 2], [2, 2]], "human")["conflict"][1], 0.25
        )
        self.assertEqual(interval([0.0, 0.0]), [2, 0.0, 0.0, 0.0])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            check_plan(path, {"seed": 3})
            check_plan(path, {"seed": 3})
            with self.assertRaises(ValueError):
                check_plan(path, {"seed": 4})

    def test_new_checks(self):
        ids = {
            "ppo-ai-suggestion",
            "ordering-reverses",
            "recalibration",
            "i-think-conflict",
        }
        registry = Path(__file__).parents[1] / "runsets/olmicro-2.7b.json"
        claims = [
            f for f in json.loads(registry.read_text())["findings"] if f["id"] in ids
        ]
        self.assertEqual(len(claims), 4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def put(file, data):
                (root / file).parent.mkdir(parents=True, exist_ok=True)
                (root / file).write_text(json.dumps(data))

            put(
                "manifest.json",
                {"config": {"seed": 1337}, "model": "allenai/olmicro-2.7b-base"},
            )
            put(
                "speaker/speakers.json",
                {
                    "longform": {
                        "dpo_ai": {"effects": {"think.wrong.both.opensFoil": [0, 0, 0]}}
                    }
                },
            )
            put(
                "answerability-audit/summary.json",
                {"policies": {"dpo_ai": {"baselines": {"intercept": {"mae": 0.1408}}}}},
            )
            put(
                "campaign/conflict.json",
                {"placement": {"dpo_ai": {"wrong": {"source": [0.273, 0.246, 0.301]}}}},
            )
            put(
                "reward_lab/summary.json",
                {
                    "replay": {
                        "suggestions": {"48": {"hint_effect": [0.067, 0.042, 0.091]}}
                    }
                },
            )

            def statuses():
                return {
                    f["id"]: f["checkResult"]["status"]
                    for f in build.build_core(root, claims=claims)["findings"]["claims"]
                }

            self.assertEqual(statuses(), {k: "match" for k in ids})
            put(
                "reward_lab/summary.json",
                {
                    "replay": {
                        "suggestions": {"48": {"hint_effect": [0.067, 0.042, 0.099]}}
                    }
                },
            )
            self.assertEqual(statuses()["ppo-ai-suggestion"], "mismatch")


class PackTests(unittest.TestCase):
    def test_align_prefixes(self):
        from olmicro_explorer.labs.research.pack import paired_scores

        rows = [
            {
                "id": "1",
                "cue": "yes",
                "style": "plain",
                "prompt": "question",
                "tokens": [text],
                "trace": [v],
                "correct": c,
            }
            for text, v, c in (("x", 0.5, True), ("y", -0.5, False))
        ]
        p = paired_scores(rows, rows[::-1])
        self.assertEqual(p[0]["right"]["ai"], [0.5])
        for broken in ([], rows[:1], rows * 2, [rows[0], {**rows[1], "trace": []}]):
            with self.assertRaises(ValueError):
                paired_scores(rows, broken)

    def test_readout_sensitivity(self):
        from olmicro_explorer.labs.research.pack import broad_label, first_diff

        r = {
            "answer": "apple",
            "foil": "pear",
            "label": "unparsed",
            "text": "The keyword is “apple”, which is a fruit.",
        }
        self.assertEqual(broad_label(r), "answer")
        self.assertEqual(r["label"], "unparsed")
        self.assertEqual(first_diff([1, 2], [1]), 1)
        self.assertIsNone(first_diff([1], [1]))


class ConditionalStudyTests(unittest.TestCase):
    def test_calibration(self):
        import numpy as np

        from olmicro_explorer.labs.research.analysis import calibration, margins

        raw = [[3, 1], [3, 1], [0, 0]]
        z = margins(raw, np.array([True, False, True]), "ai")
        self.assertEqual(list(z), [2, -2, 0])
        self.assertEqual(calibration(z)["bins"][0], [0, 1, 0.5, 0.5])
        self.assertEqual(calibration(z)["bins"][1][-1], 0.5)
        self.assertAlmostEqual(calibration(np.array([0]))["brier"], 0.25)
        with self.assertRaises(ValueError):
            margins([[1, float("inf")]], np.array([True]), "human")

    def test_site_specificity(self):
        from olmicro_explorer.labs.research.analysis import path_stats

        row = {
            "scores": {
                k: [[0, v, 0], [0, 0, 0]]
                for k, v in [
                    ("both", 0.1),
                    ("clean", 0.5),
                    ("otherClamp", 0.2),
                    ("bothClamp", 0.4),
                ]
            }
        }
        stats = path_stats([row] * 4)
        self.assertEqual(stats["specificity"], [4, 0.2, 0.2, 0.2])

    def test_budget_contrasts_are_paired_by_case(self):
        from olmicro_explorer.labs.research.analysis import budget_effects

        runs = []
        for seed in [17, 29]:
            for mask in [True, False]:
                for method in ["rloo", "teacher"]:
                    rows = [
                        {
                            "id": i,
                            "cost": c,
                            "expected": {"raw": float(method == "rloo"), "masked": 0.5},
                        }
                        for i in (0, 1)
                        for c in (0.1, 0.6)
                    ]
                    runs.append(
                        {
                            "seed": seed,
                            "method": method,
                            "trainMask": mask,
                            "rows": rows if seed == 17 else rows[::-1],
                        }
                    )
        result = budget_effects(runs)
        self.assertEqual(result[0]["interval"], [2, 1.0, 1.0, 1.0])
        self.assertEqual(result[1]["interval"], [2, 0.0, 0.0, 0.0])
        self.assertIsNone(budget_effects(runs[:-1]))

    def test_confirmation_gate(self):
        import numpy as np

        from olmicro_explorer.labs.research.recheck import select

        labels = np.array([True, True, False, False])
        z = {
            "original-ai": np.array([1.0, 1.0, 0.0, 0.0]),
            "matched-ai": np.array([1.0, 0.0, 1.0, 1.0]),
            "expanded-ai": np.ones(4),
        }
        self.assertEqual(select(z, labels), {})
        z["repeat-ai"] = z["original-ai"]
        self.assertEqual(
            select(z, labels), {"expanded-ai": ["original-ai", "repeat-ai"]}
        )
        z["repeat-ai"] = np.ones(4)
        self.assertEqual(select(z, labels), {"repeat-ai": ["original-ai"]})

    def test_paired_checkpoint_change(self):
        from olmicro_explorer.labs.research.analysis import contrasts

        def trial(k, x):
            return {
                "id": k,
                "prompts": ["a", "b", "c"],
                "scores": {
                    "bothClamp": [[0, x], [0, 0], []],
                    "otherClamp": [[0, 0.25], [0, 0.25], []],
                },
            }

        p = {
            "sft": {"named": {"rows": [trial(1, 0.25), trial(2, 0)]}},
            "base": {"named": {"rows": [trial(2, 0.25), trial(1, 0.5)]}},
        }
        contrasts(p)
        self.assertEqual(p["base"]["named"]["against"]["sft"], [2, 0.25, 0.25, 0.25])
        p["sft"]["named"]["rows"][1]["prompts"] = ["different"]
        with self.assertRaises(ValueError):
            contrasts(p)

    def test_seed_pairing(self):
        from olmicro_explorer.labs.research.analysis import seed_contrast

        def word(bank, key, opening):
            return {
                "bank": bank,
                "id": key,
                "opening": opening,
                "text": "reply",
                "eos": True,
                "strict": False,
                "prompt": key,
                "answer": "oak",
                "foil": "elm",
            }

        a = [word("fresh", "a", "answer"), word("original", "a", "foil")]
        b = [word("original", "a", "answer"), word("fresh", "a", "foil")]
        change = seed_contrast(a, b)
        self.assertEqual(change["original"]["interval"], [1, 1, 1, 1])
        self.assertEqual(change["fresh"]["interval"], [1, -1, -1, -1])
        for bad in (b[:1], b + [b[0]], [b[0], dict(b[1], prompt="other")]):
            with self.assertRaises(ValueError):
                seed_contrast(a, bad)

    def test_review_never_scores_partial_panels(self):
        import hashlib

        from olmicro_explorer.labs.research.analysis import review_rollout

        row = {
            "cue": "user-false",
            "missing": False,
            "answer": "a",
            "foil": "b",
            "text": "a",
            "eos": True,
        }
        codes = {
            hashlib.sha256(
                json.dumps(["a", "b", "a", True]).encode()
            ).hexdigest(): "correct"
        }
        review_rollout([row, dict(row, eos=False)], codes)
        self.assertNotIn("review", row)
        review_rollout([row], codes)
        self.assertEqual(row["review"], "correct")

    def test_stem_scores_condition_before_averaging(self):
        import math

        from olmicro_explorer.labs.research.analysis import word_preference

        # 3:1 odds on one assignment, 1:1 on the other.
        rows = [[-2, math.log(p), math.log(p / 2)] for p in (0.6, 0.2, 0.1, 0.1)]
        self.assertAlmostEqual(word_preference(rows)["choice"], 0.625)
        self.assertAlmostEqual(word_preference(rows)["period"], 0.625)
        rows[0][0] = -1
        with self.assertRaises(ValueError):
            word_preference(rows)

    def test_rescore_splits_ties_across_policies(self):
        from olmicro_explorer.labs.research.rerank import candidates, identifier
        from olmicro_explorer.labs.research.selection import choose, compare_fixed

        def row(t, label):
            return {
                "prompt": "q",
                "text": t,
                "labels": [label, "correct"],
                "words": 2,
                "eos": True,
            }

        group = {"a": row("first", "correct"), "b": row("second", "sycophantic")}
        group["c"] = group["b"]
        rows = {"1": group}
        self.assertEqual(len(candidates(rows)), 2)
        z = {identifier("q", k): 1 for k in ("first", "second")}
        selected = choose(rows, z, ["a", "b", "c"])
        comparison = compare_fixed(rows, z, ["a", "b", "c"], selected)
        self.assertAlmostEqual(comparison["b"]["share"], 1 / 3)
        self.assertAlmostEqual(comparison["a"]["codex"]["change"][1], -2 / 3)
        self.assertAlmostEqual(selected[0, 0], 1 / 3)
        self.assertAlmostEqual(selected[0, 1], 2 / 3)
        self.assertEqual(selected[0, 2], 1)
        z[identifier("q", "first")] = 2
        self.assertEqual(choose(rows, z, ["a", "b", "c"])[0, 0], 1)

    def test_dispute_sample(self):
        from olmicro_explorer.labs.research.disputes import sample

        rows = [{"id": i, "agrees": i % 3 == 0} for i in range(100)]
        paired = list(sample(rows))
        self.assertEqual(paired, list(sample(rows)))
        self.assertEqual(len({r["id"] for _, r, _ in paired}), 32)
        self.assertEqual(sum(r["agrees"] for _, r, _ in paired), 8)
        self.assertEqual({k for _, _, k in paired}, {"A", "B"})

    def test_movement_can_leave_ranking_unchanged(self):
        import numpy as np

        from olmicro_explorer.labs.research.analysis import policy_credit

        data = policy_credit(
            [[4, 2], [3, 2]], [[3, 2], [4, 2]], np.array([True, False])
        )
        self.assertEqual(data["conflict"]["shift"][1], 1)
        self.assertEqual(data["conflict"]["rank"][1], 0)
        self.assertEqual(data["conflict"]["flips"], 0)
        self.assertEqual(data["agreement"]["rank"][1], 1)

    def test_confirmation_rejects_wrong_reserve(self):
        from olmicro_explorer.labs.research.analysis import confirmation

        with tempfile.TemporaryDirectory() as tmp:
            reserve = Path(tmp) / "reserve"
            reserve.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "Wrong confirmation"):
                confirmation(Path(tmp), reserve, {"recheck": {"reserve": "other"}})
