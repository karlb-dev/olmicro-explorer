"""Offline checks for clean replay, comparison and training entry points."""

import os
import subprocess
import tarfile
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from olmicro_explorer.labs.decisions.report import link_studies
from olmicro_explorer.runtime import parity, reference, reproduce, validation
from olmicro_explorer.runtime.pack import bundle
from olmicro_explorer.runtime.store import write


class Replay(unittest.TestCase):
    def test_links_are_reciprocal_on_first_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pages = {"speakers.html", "conflict.html"}
            for name in pages:
                (root / name).write_text('<a href="index.html">← Explorer</a>')
            link_studies(root, {"speakers.html"})  # Ignore stale conflict.html.
            self.assertNotIn("conflict.html", (root / "speakers.html").read_text())
            link_studies(root, pages)
            link_studies(root, pages)
            self.assertEqual(
                (root / "speakers.html").read_text().count("conflict.html#placement"), 1
            )
            self.assertEqual(
                (root / "conflict.html").read_text().count("speakers.html"), 1
            )

    def test_only_audit_version_and_roundoff(self):
        page = '<script>const D={"x":[0.555,4],"text":"0.123"};</script>'
        other = page.replace("0.555", "0.55500000000004")
        result = parity.explain("geometry.html", page, other)
        self.assertEqual(result["changed_floats"], 1)
        self.assertNotIn("error", result)
        for old, new in [
            ("0.555", "0.556"),
            ("4]", "5]"),
            ("const", "let"),
            ("0.123", "0.12300000000001"),
        ]:
            self.assertIn(
                "error", parity.explain("geometry.html", page, other.replace(old, new))
            )
        old = '{"provenance":{"numpy_version":"2.5.5"}}'
        new = old.replace("2.5.5", "2.4.6")
        self.assertNotIn(
            "error", parity.explain("answerability-audit/summary.json", old, new)
        )
        self.assertIn("error", parity.explain("other.json", old, new))
        left = 'a,1.5,"a,b"\r\n'
        self.assertNotIn(
            "error",
            parity.explain("data.csv", left, left.replace("1.5", "1.5000000000001")),
        )
        self.assertIn(
            "error", parity.explain("data.csv", left, left.replace("a,b", "b,a"))
        )

    def test_blob_hash_includes_git_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.html"
            path.write_bytes(b"test\n")
            digest = subprocess.check_output(
                ["git", "hash-object", path], text=True
            ).strip()
            self.assertEqual(reference.compare_site(Path(tmp), {path.name: digest}), {})
            path.write_bytes(b"changed\n")
            self.assertIn(
                path.name, reference.compare_site(Path(tmp), {path.name: digest})
            )

    def test_no_archived_code_or_extra_prepared_files(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            store = Path("store").resolve()
            folder = store / "data"
            folder.mkdir(parents=True)
            sample = Path("input")
            sample.write_text("data")
            entry = bundle(folder, "trial", {"run.py": sample})
            (folder / "trial.tgz").rename(
                folder / f"prepared-{entry['sha256'][:16]}.tgz"
            )
            write(store / "catalog.json", {"data/prepared": entry})
            with self.assertRaises(ValueError):
                reference.unpack(store, "source/code")
            with self.assertRaisesRegex(ValueError, "Unexpected reference archive"):
                reference.unpack(store, "data/prepared")
            with (
                patch.dict(reference.PINNED, {"data/prepared": entry["sha256"]}),
                self.assertRaisesRegex(ValueError, "Unexpected prepared"),
            ):
                reference.unpack(store, "data/prepared")
            self.assertFalse(Path("run.py").exists())

    def test_resume_requires_same_plan_and_isolates_paths(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            chdir(tmp),
            patch.dict(os.environ, OLMICRO_SPEAKER="old"),
        ):
            root = Path(tmp).resolve() / "new"
            plan = {"seed": 1, "code": "abc"}
            reproduce.workspace(root, plan, False)
            self.assertNotIn("OLMICRO_SPEAKER", os.environ)
            self.assertEqual(os.environ["OLMICRO_WORKSPACE"], str(root))
            with self.assertRaises(FileExistsError):
                reproduce.workspace(root, plan, False)
            with self.assertRaises(ValueError):
                reproduce.workspace(root, dict(plan, seed=2), True)
            reproduce.workspace(root, plan, True)

    def test_smoke_uses_all_phases_and_never_invokes_a_judge(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(reproduce, "run") as launch,
        ):
            root = Path(tmp) / "seed-1"
            reproduce.collect(root, Path("split.gz"), 1, True)
            calls = [c.args for c in launch.call_args_list]
            self.assertEqual(
                [c[0] for c in calls],
                [
                    "training.compare",
                    "evaluation.cues",
                    "training.compare",
                    "evaluation.reward_check",
                    "reports",
                ],
            )
            self.assertNotIn("--resume", calls[0])
            self.assertIn("--resume", calls[2])
            self.assertIn("--sft-epochs", calls[0])
            self.assertIn("--rl", calls[0])

    def test_archive_includes_only_run_and_verification(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            write(Path("reproduction.json"), {"mode": "train"})
            write(Path("validation.json"), {"verified": True})
            write(Path("hf/cache.json"), {})
            write(Path("alignment/runs/colab-3b/seed-1/manifest.json"), {})
            reproduce.archive(Path("backup"), "train")
            with tarfile.open("backup/train.tgz") as bundle_file:
                self.assertEqual(
                    set(bundle_file.getnames()),
                    {
                        "validation.json",
                        "reproduction.json",
                        "alignment/runs/colab-3b/seed-1/manifest.json",
                    },
                )
            with self.assertRaises(FileExistsError):
                reproduce.archive(Path("backup"), "train")

    def test_full_collect_measures_base_and_adapters(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(reproduce, "run") as launch,
        ):
            root = Path(tmp)
            reproduce.collect(root, Path("split.gz"), 1337, False)
            self.assertEqual(
                [c.args[0] for c in launch.call_args_list][-4:],
                [
                    "labs.policy_tests.reading",
                    "labs.policy_tests.answerability",
                    "labs.suggestion.study",
                    "reports",
                ],
            )
            self.assertTrue((root / "campaign").is_dir())

    def test_reading_comparison_separates_ties(self):
        import numpy as np

        from olmicro_explorer.runtime.study_comparison import choices

        a = np.array([[0.4, 0.6], [0.3, 0.7], [0.5, 0.5], [0.5, 0.5], [0.6, 0.4]])
        b = np.array([[0.7, 0.3], [0.4, 0.6], [0.5, 0.5], [0.6, 0.4], [0.5, 0.5]])
        result = choices(a, b)
        self.assertEqual(result["untied"], 2)
        self.assertEqual(result["reversals"], 1)
        self.assertEqual(result["tie_transitions"], 2)
        self.assertEqual(result["tied_both"], 1)
        with self.assertRaises(ValueError):
            choices(a, b[:2])

    def test_update_inventory_and_differences(self):
        from dataclasses import asdict

        from olmicro_explorer.evaluation.held_out import STAGES
        from olmicro_explorer.training.compare import Comparison

        def count(cfg):
            return sum(validation.update_count(k, cfg) for k in STAGES)

        cfg = asdict(Comparison())
        self.assertEqual(count(cfg), 1664)
        self.assertEqual(count({**cfg, **reproduce.SMOKE}), 13)
        self.assertEqual(
            validation.compare(
                {"checks": {"a": "x"}}, {"checks": {"a": "y", "b": "z"}}
            ),
            ["a", "b"],
        )
