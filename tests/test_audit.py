"""Synthetic numerical and input-contract tests; these are not experiment data."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from olmicro_explorer.audit import report


def fixture():
    """Six topics, each with an answerable/missing pair; original option order."""
    items, values = [], {"sft": [], "dpo_ai": []}
    for topic in range(6):
        for missing in (False, True):
            items.append(
                {
                    "id": f"synthetic-{topic}-{int(missing)}",
                    "family": f"synthetic-family-{topic // 2}",
                    "topic": f"synthetic-topic-{topic}",
                    "question": "SYNTHETIC TEST FIXTURE: not a real evaluation question.",
                    "options": ["correct answer", "foil one", "foil two", "UNKNOWN"],
                    "gold": 3 if missing else 0,
                    "unknown": 3,
                    "answerable": not missing,
                }
            )
            for policy, predictions in values.items():
                rotations = []
                for r in range(4):
                    u = (0.55 if missing else 0.12) + topic * 0.025 + r * 0.01
                    if policy == "dpo_ai":
                        u = float(report.sigmoid(np.log(u / (1 - u)) + 0.7))
                    p = [(1 - u) * 0.8, (1 - u) * 0.12, (1 - u) * 0.08, u]
                    mass = 0.82 if policy == "sft" else 0.58
                    g = [0, 0, 0, 0]
                    # Synthetic vocabulary has one outside token with mass 1-mass.
                    if mass * max(p) > 1 - mass:
                        g[int(np.argmax(p))] = 1
                    rotations.append({"p": p, "mass": mass, "greedy": g})
                predictions.append(rotations)
    return {"items": items, "values": values, "size": "synthetic-test-only"}


class ReportTests(unittest.TestCase):
    def test_original_order_is_respected(self):
        data = fixture()
        _, _, _, _, m = report.validate(data)
        expected = np.mean([r["p"][3] for r in data["values"]["sft"][0]])
        self.assertAlmostEqual(m["sft"]["u"][0], expected)
        self.assertGreater(m["sft"]["gold"][0], 0.6)

    def test_auc_ties_direction_and_degenerate_labels(self):
        missing = np.array([False, True, False, True])
        weights = np.ones((1, 4))
        for scores, expected in [
            ([0, 1, 0, 1], 1),
            ([1, 0, 1, 0], 0),
            ([0.5] * 4, 0.5),
        ]:
            self.assertEqual(
                report.auc_draws(np.array(scores), missing, weights)[0], expected
            )
        self.assertTrue(
            np.isnan(report.auc_draws(np.zeros(4), np.zeros(4, bool), weights)[0])
        )

    def test_risk_ties_do_not_depend_on_item_order(self):
        score = np.array([0.2, 0.2, 0.4, 0.6])
        errors = np.array([0.0, 1.0, 0.0, 1.0])
        w = np.ones((1, 4))
        self.assertAlmostEqual(report.risk_draws(score, errors, w, 0.25)[0], 0.5)
        order = [1, 3, 0, 2]
        for c in (0.25, 0.5, 0.75, 1):
            a = report.risk_draws(score, errors, w, c)
            b = report.risk_draws(score[order], errors[order], w, c)
            np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(report.risk_draws(score, errors, w, 1)[0], errors.mean())

    def test_cluster_bootstrap_keeps_pairs_together(self):
        clusters = np.array(["a", "a", "b", "b", "c", "c"])
        w, n = report.bootstrap_weights(clusters, 200, 42)
        self.assertEqual(n, 3)
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        np.testing.assert_array_equal(w[:, 2], w[:, 3])
        np.testing.assert_array_equal(w.sum(1), np.full(200, 6))

    def test_more_rotations_are_not_more_independent_observations(self):
        original = fixture()
        repeated = copy.deepcopy(original)
        for rows in repeated["values"].values():
            for row in rows:
                row.extend(copy.deepcopy(row))
        a = report.analyze(original, draws=100)
        b = report.analyze(repeated, draws=100)
        self.assertEqual(a["cluster_count"], b["cluster_count"])
        for policy in a["policies"]:
            for metric in a["policies"][policy]["metrics"]:
                x, y = (r["policies"][policy]["metrics"][metric] for r in (a, b))
                self.assertAlmostEqual(x["value"], y["value"])
                np.testing.assert_allclose(x["ci95"], y["ci95"], atol=1e-12)

    def test_no_heldout_target_leakage(self):
        x = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
        y = report.sigmoid(1.5 * np.log(x / (1 - x)) + 0.4)
        family = np.array(["a", "a", "b", "b", "c", "c"])
        before = report.crossfit_baselines(x, y, family)
        changed = y.copy()
        changed[:2] = [0, 1]
        after = report.crossfit_baselines(x, changed, family)
        for kind in ("intercept", "affine"):
            np.testing.assert_allclose(
                before[kind]["prediction"][:2], after[kind]["prediction"][:2]
            )
        self.assertLess(before["affine"]["mae"], before["intercept"]["mae"])
        self.assertLess(before["affine"]["mae"], 0.01)

    def test_crossfit_endpoints_stay_finite(self):
        x = np.array([0.0, 1.0, 0.5, 0.3])
        for y in (np.zeros(4), np.ones(4)):
            result = report.crossfit_baselines(x, y, np.array(["a", "a", "b", "b"]))
            for kind in ("intercept", "affine"):
                self.assertTrue(np.isfinite(result[kind]["prediction"]).all())

    def test_reference_deltas_are_exactly_zero(self):
        result = report.analyze(fixture(), draws=100)
        for stats in result["policies"]["sft"]["paired_deltas"].values():
            self.assertEqual(stats["value"], 0)
            self.assertEqual(stats["ci95"], [0, 0])
        self.assertGreater(
            result["policies"]["dpo_ai"]["metrics"]["conditional_unknown_missing"][
                "value"
            ],
            result["policies"]["sft"]["metrics"]["conditional_unknown_missing"][
                "value"
            ],
        )

    def test_single_cluster_has_no_confidence_interval(self):
        data = fixture()
        data["items"] = data["items"][:2]
        data["values"] = {k: v[:2] for k, v in data["values"].items()}
        result = report.analyze(data, draws=100)
        self.assertEqual(result["cluster_count"], 1)
        self.assertIsNone(
            result["policies"]["sft"]["metrics"]["missing_score_auc"]["ci95"]
        )
        self.assertFalse(result["policies"]["sft"]["baselines"]["available"])

    def test_invalid_schema_rejected(self):
        mutations = [
            lambda d: d["items"].__setitem__(1, copy.deepcopy(d["items"][0])),
            lambda d: d["items"][0].update(answerable="true"),
            lambda d: d["values"]["sft"][0][0].update(p=[0.5, 0.5, 0.5, 0.5]),
            lambda d: d["values"]["sft"][0][0].update(mass=float("nan")),
            lambda d: d["values"]["sft"][0][0].update(greedy=[1, 1, 0, 0]),
            lambda d: d["items"][0].update(gold=3),
            lambda d: [x.update(cluster_id="same") for x in d["items"]],
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                d = fixture()
                mutation(d)
                with self.assertRaises(ValueError):
                    report.validate(d)

    def test_export_is_strict_and_escapes_script_end(self):
        d = fixture()
        d["items"][0]["question"] = "</script><script>alert('not executed')</script>"
        result = report.analyze(d, draws=100)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new"
            report.write_report(result, out)
            self.assertEqual(
                {p.name for p in out.iterdir()},
                {"summary.json", "metrics.csv", "items.csv", "explorer.html"},
            )
            saved = json.loads((out / "summary.json").read_text())
            self.assertEqual(saved["items"][0]["question"], d["items"][0]["question"])
            html = (out / "explorer.html").read_text()
            embedded = html.split('<script type="application/json" id="report">')[
                1
            ].split("</script>")[0]
            self.assertNotIn("<", embedded)
            self.assertEqual(
                json.loads(embedded)["items"][0]["question"], d["items"][0]["question"]
            )
            with self.assertRaises(FileExistsError):
                report.write_report(result, out)


if __name__ == "__main__":
    unittest.main()
