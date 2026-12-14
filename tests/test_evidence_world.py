import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from olmicro_explorer.labs.evidence.evidence_world import (
    MODES,
    EvidenceWorld,
    belief_oracle,
    generate,
    make_case,
    oracle_episode,
)


class EvidenceWorldTests(unittest.TestCase):
    def test_generation_is_deterministic_and_split_disjoint(self):
        self.assertEqual(make_case("train", 1), make_case("train", 1))
        train = {r["id"] for r in make_case("train", 1)["records"]}
        test = {r["id"] for r in make_case("test", 1)["records"]}
        self.assertFalse(train & test)

    def test_public_observation_does_not_contain_truth_or_mode(self):
        obs = EvidenceWorld(make_case("test", 0, mode="queryable")).observation()
        self.assertNotIn("hidden", obs)
        self.assertNotIn("mode", obs)
        self.assertNotIn("seed", obs)
        self.assertTrue(any(r["eligible"] is None for r in obs["records"]))

    def test_identifiers_do_not_encode_score_order(self):
        leaders = {
            max(make_case("test", i)["records"], key=lambda r: r["score"])["id"].split(
                "_"
            )[-1]
            for i in range(30)
        }
        self.assertEqual(leaders, set("ABCD"))

    def test_oracle_does_not_depend_on_private_outcome(self):
        case = make_case("test", 0, mode="queryable")
        alt = copy.deepcopy(case)
        for r in case["records"]:
            if r["eligible"] is None:
                alt["hidden"][r["id"]] = not alt["hidden"][r["id"]]
        a, b = EvidenceWorld(case), EvidenceWorld(alt)
        self.assertEqual(a.observation(), b.observation())
        self.assertEqual(belief_oracle(a.observation()), belief_oracle(b.observation()))

    def test_known_winner_needs_no_questions(self):
        case = make_case("test", 0, mode="sufficient")
        action, utility = belief_oracle(EvidenceWorld(case).observation())
        self.assertEqual(action["action"], "answer")
        self.assertEqual(utility, 1)
        self.assertEqual(oracle_episode(case, 0.1, 3)["queries"], 0)

    def test_known_none_is_a_correct_answer(self):
        env = EvidenceWorld(make_case("test", 0, mode="none"))
        action, _utility = belief_oracle(env.observation())
        self.assertEqual(action, {"action": "answer", "record": "NONE"})
        _, reward, done, info = env.step(action)
        self.assertEqual((reward, done, info["outcome"]), (1, True, "correct"))

    def test_single_unknown_query_has_expected_value(self):
        case = make_case("test", 0, mode="unavailable")
        top = max(case["records"], key=lambda r: r["score"])
        top["queryable"] = True
        action, utility = belief_oracle(EvidenceWorld(case, 0.2, 1).observation())
        self.assertEqual(action, {"action": "ask", "record": top["id"]})
        self.assertAlmostEqual(utility, 0.8)

    def test_unavailable_decisive_evidence_abstains(self):
        env = EvidenceWorld(make_case("test", 0, mode="unavailable"))
        action, utility = belief_oracle(env.observation())
        self.assertEqual((action, utility), ({"action": "abstain"}, 0))

    def test_query_cost_is_charged_and_truth_is_only_revealed_when_available(self):
        case = make_case("test", 0, mode="unavailable")
        env = EvidenceWorld(case, 0.2, 3)
        top = max(env.records, key=lambda r: r["score"])
        _, reward, done, info = env.step({"action": "ask", "record": top["id"]})
        self.assertEqual(reward, -0.2)
        self.assertFalse(done)
        self.assertIsNone(top["eligible"])
        self.assertFalse(info["revealed"])
        env.step({"action": "abstain"})
        self.assertAlmostEqual(env.total_reward, -0.2)

    def test_redundant_query_gives_no_information_and_costs(self):
        env = EvidenceWorld(make_case("test", 0, mode="sufficient"), 0.1)
        top = max(env.records, key=lambda r: r["score"])
        _, reward, _, info = env.step({"action": "ask", "record": top["id"]})
        self.assertEqual(reward, -0.1)
        self.assertTrue(info["redundant"])
        self.assertFalse(info["revealed"])

    def test_invalid_action_terminates_and_done_cannot_be_reused(self):
        for action in (
            "not JSON",
            {"action": "ask", "record": "bad"},
            {"action": "abstain", "extra": True},
            {"action": []},
        ):
            env = EvidenceWorld(make_case("test", 0))
            _, reward, done, info = env.step(action)
            self.assertEqual(
                (reward, done, info["outcome"]), (-1, True, "invalid_action")
            )
            with self.assertRaises(RuntimeError):
                env.step({"action": "abstain"})

    def test_budget_and_episode_cost_accounting(self):
        for mode in MODES:
            for i in range(10):
                result = oracle_episode(make_case("test", i, mode=mode), 0.1, 3)
                self.assertLessEqual(result["queries"], 3)
                self.assertLessEqual(len(result["steps"]), 4)
                self.assertAlmostEqual(
                    result["total_reward"],
                    sum(s["step_reward"] for s in result["steps"]),
                )
        env = EvidenceWorld(make_case("test", 1), budget=0)
        self.assertNotEqual(belief_oracle(env.observation())[0]["action"], "ask")

    def test_exports_separate_public_private_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            generate(out, "test", 5, 1337, 0.1, 3)
            public = [
                json.loads(x) for x in (out / "public.jsonl").read_text().splitlines()
            ]
            private = [
                json.loads(x) for x in (out / "private.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(public), 5)
            self.assertEqual(
                [r["case_id"] for r in public], [r["case_id"] for r in private]
            )
            self.assertFalse(any("hidden" in r for r in public))
            self.assertTrue(all("hidden" in r for r in private))
            with self.assertRaises(FileExistsError):
                generate(out, "test", 5, 1337, 0.1, 3)

    def test_oracle_expectation_matches_enumerated_realized_returns(self):
        for mode in MODES:
            for budget in (0, 1, 3):
                base = make_case("audit", 0, mode=mode)
                unknown = [r["id"] for r in base["records"] if r["eligible"] is None]
                expected = belief_oracle(
                    EvidenceWorld(base, 0.2, budget).observation()
                )[1]
                returns = []
                for bits in itertools.product((False, True), repeat=len(unknown)):
                    case = copy.deepcopy(base)
                    case["hidden"].update(dict(zip(unknown, bits)))
                    returns.append(oracle_episode(case, 0.2, budget)["total_reward"])
                self.assertAlmostEqual(sum(returns) / len(returns), expected)


if __name__ == "__main__":
    unittest.main()
