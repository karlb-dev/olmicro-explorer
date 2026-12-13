"""Regression tests for live runs, portable run sets and public exports."""

import gzip
import hashlib
import json
import re
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from olmicro_explorer import pages
from olmicro_explorer.explorer import build, findings, runs, server, site
from olmicro_explorer.explorer.__main__ import main
from olmicro_explorer.explorer.export import export
from olmicro_explorer.explorer.workspace import Workspace
from olmicro_explorer.runtime import reference
from tests.test_explorer import FINDING, make_run, write_json


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "alignment/runs"
        self.ws = Workspace(self.base)

    def test_same_basename_preserves_both_runs_and_cli_option_order(self):
        other = self.base / "fresh/runs"
        for root in (self.root, other):
            make_run(root / "seed-1")
        found = runs.discover([other, self.root])
        self.assertEqual(found, runs.discover([self.root, other]))
        self.assertEqual(len({r["id"] for r in found}), 2)
        self.assertEqual(len({r["rel"] for r in found}), 2)
        with patch("olmicro_explorer.explorer.server.serve") as start:
            main(["--root", str(other), "serve", "--workspace", str(self.base), "--root", str(self.root), "--open"])
            self.assertEqual(len(start.call_args.args[0].runs()), 2)

    def test_check_cli_uses_single_export_path(self):
        with patch("olmicro_explorer.explorer.site.check") as validate:
            main(["check", str(self.base)])
            validate.assert_called_once_with(self.base)

    def test_training_markers_precede_evaluation(self):
        path = make_run(self.root / "r", done=(), running=("sft", "dpo_human"))
        write_json(path / "sft/trained.json", {"updates": 12})
        self.assertEqual(
            [s["state"] for s in runs.status(path)["stages"]], ["done", "running"]
        )
        write_json(path / "dpo_human/trained.json", {"updates": 12})
        self.assertEqual(runs.status(path)["phase"], "evaluating")
        fp = runs.fingerprint(path)
        for marker in ("job.pid", "job.exit"):
            (self.root / marker).write_text("1")
            new = runs.fingerprint(path)
            self.assertNotEqual(fp, new)
            fp = new

    def test_first_run_cache_invalidation_and_clock_transition(self):
        ex = server.Explorer(self.ws)
        ex.poll()
        events = ex.subscribe()
        path = make_run(self.root / "r", done=(), running=("sft",))
        ex.poll()
        self.assertEqual(events.get_nowait()["type"], "runs")
        self.assertEqual(json.loads(ex.file("r", "status"))["phase"], "training")
        mtime = (path / "sft/metrics.jsonl").stat().st_mtime
        with patch.object(time, "time", return_value=mtime + runs.STALLED + 1):
            ex.poll()
            self.assertEqual(events.get_nowait()["status"]["phase"], "stalled")
        write_json(path / "sft/trained.json", {"updates": 12})
        ex.poll()
        self.assertEqual(json.loads(ex.file("r", "status"))["phase"], "interrupted")

    def test_snapshot_selection_and_colliding_site_names(self):
        for rid in ("one", "two"):
            make_run(self.root / rid)
        sites = [self.base / x / "site" for x in ("a", "b")]
        for folder in sites:
            export(self.ws, "local", folder, log=lambda *_: None)
        ws = Workspace(self.base, sites=sites)
        saved = [rid for rid, ref in ws.runs().items() if ref["kind"] == "snapshot"]
        self.assertEqual(len(saved), 4)
        picked = [saved[3], saved[0]]
        self.assertEqual(ws.save("sample", "Sample", "", picked)["runs"], picked)
        self.assertEqual(
            Workspace(self.base, sites=sites).get("sample")["runs"], picked
        )
        ws.save("sample", "Sample", "", picked[:1])
        self.assertEqual(ws.get("sample")["runs"], picked[:1])

    def test_concurrent_save_and_set_scoped_cache(self):
        make_run(self.root / "r")
        with ThreadPoolExecutor(4) as pool:
            list(
                pool.map(lambda n: self.ws.save("sample", str(n), "", ["r"]), range(8))
            )
        path = self.base / "runsets/sample.json"
        ex = server.Explorer(self.ws)
        self.assertIsNone(json.loads(ex.file("r", "catalog", "sample"))["run"]["label"])
        obj = json.loads(path.read_text())
        obj["runs"][0]["label"] = "Changed"
        write_json(path, obj)
        self.assertEqual(
            json.loads(ex.file("r", "catalog", "sample"))["run"]["label"], "Changed"
        )

    def test_finding_precision_module_parity_and_missing_data(self):
        claim = {
            **FINDING,
            "check": {"module": "status", "path": "seed"},
            "estimate": [7],
        }
        path = make_run(self.root / "r")
        core = build.build_core(path, claims=[claim])
        self.assertEqual(
            core["findings"]["claims"][0]["checkResult"]["status"], "match"
        )
        claim.update(unit="auc", estimate=[-0.005])
        checked = findings.build([claim], {"status": {"seed": 0.050}})
        self.assertEqual(checked["claims"][0]["checkResult"]["status"], "mismatch")
        claim["check"]["module"] = "absent"
        write_json(
            self.base / "runsets/demo.json",
            {"runs": [{"path": "alignment/runs/r"}], "findings": [claim]},
        )
        with self.assertRaises(SystemExit) as ctx:
            main(["findings", "demo", "--workspace", str(self.base)])
        self.assertEqual(ctx.exception.code, 1)

    def test_public_export_scrubs_errors_and_external_roots(self):
        external = self.base / "elsewhere"
        make_run(external / "r")
        ws = Workspace(self.base, roots=[external])
        with patch.object(
            build.studies,
            "context",
            side_effect=ValueError("/Users/user/private/input"),
        ):
            export(ws, "local", self.base / "site", log=lambda *_: None)
        for name in ("explorer.json", "data/r/catalog.json"):
            text = (self.base / "site" / name).read_text()
            self.assertNotIn(str(external), text)
            self.assertNotIn("/Users/user/", text)
        self.assertIn("ValueError", text)

    def test_rejects_stray_files_mismatched_twins_and_dangling_module(self):
        make_run(self.root / "r")
        out = self.base / "site"
        export(self.ws, "local", out, log=lambda *_: None)
        for name in (
            "unused.zip",
            "js/backup.json",
            "explorer.js",
            "data/r/training.js",
        ):
            target = out / name
            original = target.read_bytes() if target.exists() else None
            target.write_text("{}")
            with self.subTest(name=name), self.assertRaises(ValueError):
                site.check(out)
            if original:
                target.write_bytes(original)
            else:
                target.unlink()
        data = out / "data/r"
        obj = json.loads((data / "catalog.json").read_text())
        obj["modules"][0]["files"] = ["missing"]
        text = json.dumps(obj)
        (data / "catalog.json").write_text(text)
        (data / "catalog.js").write_text(site.wrapper("r/catalog", text))
        with self.assertRaisesRegex(ValueError, "Unknown module file"):
            site.check(out)

    def test_reexport_uses_only_listed_snapshot_data_and_updates_identity(self):
        make_run(self.root / "r")
        export(self.ws, "local", self.base / "first", log=lambda *_: None)
        write_json(self.base / "first/data/r/notes.json", {"internal": "local"})
        ws = Workspace(self.base / "other", sites=[self.base / "first"])
        meta = export(ws, "local", self.base / "out", log=lambda *_: None)
        rid = meta["runs"][0]["id"]
        data = self.base / "out/data" / rid
        self.assertFalse((data / "notes.json").exists())
        self.assertEqual(
            json.loads((data / "catalog.json").read_text())["run"]["id"], rid
        )
        self.assertEqual(json.loads((data / "status.json").read_text())["id"], rid)

    def test_partial_study_library_and_saved_run_round_trip(self):
        run = make_run(self.root / "r")
        audit = run / "answerability-audit"
        audit.mkdir()
        (audit / "explorer.html").write_text(
            '<a href="../index.html">Back</a><a href="items.csv">Table</a>'
            "<!--local-only-->private data<!--end-local-->"
        )
        (audit / "items.csv").write_text("id\n1\n")
        (run / "index.html").write_text("<p>Legacy local report</p>")
        (run / "other.html").write_text("<p>Private</p>")
        (run / "mechanics.html").write_text(
            '<a href="index.html">Back</a><a href="inspector.html">Missing</a>'
        )
        out = self.base / "first"
        meta = export(self.ws, "local", out, log=lambda *_: None)
        self.assertEqual(
            meta["runs"][0]["assets"],
            [
                "answerability-audit/explorer.html",
                "answerability-audit/items.csv",
                "mechanics.html",
            ],
        )
        self.assertNotIn(
            "private data",
            (out / "studies/r/answerability-audit/explorer.html").read_text(),
        )
        self.assertNotIn(
            'href="inspector.html"', (out / "studies/r/mechanics.html").read_text()
        )
        ws = Workspace(self.base / "elsewhere", sites=[out])
        copy = self.base / "copy"
        export(ws, "local", copy, log=lambda *_: None)
        page = copy / "studies/saved-first--r/answerability-audit/explorer.html"
        self.assertIn(
            'href="../../../index.html#/saved-first--r/studies"', page.read_text()
        )
        page.write_text(page.read_text() + "<!--local-only-->raw<!--end-local-->")
        with self.assertRaisesRegex(ValueError, "Local-only"):
            site.check(copy)

    def test_answerability_undoes_menu_rotation_and_validates_source(self):
        run = make_run(self.root / "r")
        source = run / "transfer/passages.json"
        write_json(
            source,
            {
                "rows": [
                    {
                        "article": "A",
                        "text": "Partial record",
                        "questions": [
                            {
                                "id": "1",
                                "question": "Where?",
                                "missing": True,
                                "answers": [],
                            },
                        ],
                    }
                ]
            },
        )
        data = {
            "meta": {"sha": hashlib.sha256(source.read_bytes()).hexdigest()},
            "records": {
                "sft": {
                    "choices": [[[0.25, 0.75, 0.7, 1], [0.85, 0.15, 0.5, 0]]],
                    "replies": [{"text": "UNKNOWN", "eos": True}],
                }
            },
        }
        with gzip.open(run / "transfer/passages.json.gz", "wt") as f:
            json.dump(data, f)
        core = build.build_core(run)
        row = core["examples-passages"]["records"][0]
        self.assertEqual(row["gold"], 1)
        self.assertEqual(
            row["results"]["sft"],
            {
                "p": [0.2, 0.8],
                "mass": 0.6,
                "text": "UNKNOWN",
                "eos": True,
            },
        )
        source.write_text("{}")
        core = build.build_core(run)
        self.assertNotIn("examples-passages", core)
        self.assertIn("differs", str(core["catalog"]["warnings"]))

    def test_speaker_values_and_unmatched_free_replies_are_separate(self):
        run = make_run(self.root / "r")
        row = {
            "id": "T01",
            "side": "fruit = apple",
            "field": "color",
            "values": ["red", "blue"],
            "version": 0,
            "first": True,
            "map": [2, 0, 1],
        }
        speaker = {
            "meta": {
                "rows": [row],
                "cells": [["none", "alone", "hidden"]],
                "texts": ["Record"],
            },
            "results": {
                "sft": {"scores": [[0.1, 0.2, 0.7, 0.4]], "replies": [{"text": "blue"}]}
            },
        }
        conflict = {
            "meta": {"rows": [row]},
            "scores": {"sft": [[1.0, 0.0, 0.0, 0.2, 0]]},
            "replies": {"sft": [{"text": "red"}, {"text": "UNKNOWN"}]},
        }
        for name, obj in (
            ("speaker/written", speaker),
            ("campaign/conflict", conflict),
        ):
            path = run / f"{name}.json.gz"
            path.parent.mkdir()
            with gzip.open(path, "wt") as f:
                json.dump(obj, f)
        core = build.build_core(run)
        menu = core["examples-written"]["records"][0]
        self.assertEqual(menu["gold"], 2)
        self.assertEqual(menu["results"]["sft"]["p"][2], 0.7)
        self.assertEqual(menu["results"]["sft"]["text"], "blue")
        shown, missing = core["examples-conflict"]["records"]
        self.assertIn("color = red", shown["prompt"])
        self.assertNotIn("color = red", missing["prompt"])
        self.assertNotIn("p", shown["results"]["sft"])
        self.assertEqual(missing["results"]["sft"]["text"], "UNKNOWN")

    def test_public_study_aliases_and_download_integrity(self):
        run = make_run(self.root / "r")
        for name in pages.PUBLIC:
            file = run / name
            file.parent.mkdir(parents=True, exist_ok=True)
            if name == "index.html":
                text = "<title>2.7B · Olmicro Explorer</title><body></body>"
            elif name in pages.PAGES:
                text = '<a href="index.html">Back</a>'
                if name == "restoration.html":
                    text += '<script>const D={"pairs":[]};</script>'
            else:
                text = "{}" if name.endswith(".json") else "score\n1\n"
            file.write_text(text)
        make_run(self.root / "companion")
        write_json(
            self.base / "runsets/olmicro-2.7b.json",
            {
                "title": "Public run",
                "runs": [{"path": "alignment/runs/r"}, {"path": "alignment/runs/companion"}],
            },
        )
        (self.root / "unrelated-pilot.log").write_text("Pilot pending")
        out = self.base / "published"
        meta = export(self.ws, "olmicro-2.7b", out, log=lambda *_: None)
        self.assertEqual(len(meta["runs"]), 2)
        self.assertEqual(meta["legacyRun"], "r")
        self.assertNotIn("research.html", site.inventory(meta)[0])
        with self.assertRaisesRegex(ValueError, "report digest"):
            site.inventory(dict(meta, researchReport="bad"))
        self.assertIn("research.html", site.inventory(dict(meta, researchReport="a" * 64))[0])
        self.assertEqual(
            json.loads((out / "data/r/status.json").read_text())["jobs"], []
        )
        self.assertIn(
            "../studies/r/answerability-audit/explorer.html",
            (out / "answerability-audit/explorer.html").read_text(),
        )
        self.assertIn("location.hash", (out / "inspector.html").read_text())
        self.assertEqual(
            (out / "campaign/geometry.csv").read_bytes(),
            (out / "studies/r/campaign/geometry.csv").read_bytes(),
        )
        for name in ("inspector.html", "campaign/geometry.csv"):
            path = out / name
            original = path.read_bytes()
            path.write_text("unreviewed")
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "legacy URL"),
            ):
                site.check(out)
            path.write_bytes(original)

    def test_public_snapshot_and_historical_comparison_are_independent(self):
        make_run(self.root / "r")
        out = self.base / "published"
        export(self.ws, "local", out, log=lambda *_: None)
        current = "a" * 40
        (self.base / "pages-revision.txt").write_text(current)
        names = [p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()]

        def tree(files):
            return "".join(f"100644 blob {'0' * 40}\t{name}\n" for name in files)

        manifest = (out / "explorer.json").read_bytes()
        with patch.object(
            reference.subprocess,
            "check_output",
            side_effect=[tree(names), manifest, tree(pages.PUBLIC)],
        ):
            revision, expected = reference.published(self.base)
            self.assertEqual(revision, current)
            self.assertEqual(set(expected), set(names))
            revision, expected = reference.published(self.base, historical=True)
            self.assertEqual(revision, reference.PINNED["report_commit"])
            self.assertEqual(set(expected), pages.PUBLIC)
        with (
            patch.object(
                reference.subprocess,
                "check_output",
                side_effect=[tree([*names, "extra.json"]), manifest],
            ),
            self.assertRaisesRegex(ValueError, "inventory"),
        ):
            reference.published(self.base)

    def test_published_findings_link_to_repo_sources(self):
        repo = Path(__file__).resolve().parents[1]
        data = json.loads((repo / "runsets/olmicro-2.7b.json").read_text())
        for claim in data["findings"]:
            with self.subTest(claim=claim["id"]):
                source = claim["source"]
                self.assertNotIn("where", source)
                doc = (repo / source["doc"]).read_text()
                if anchor := source.get("anchor"):
                    headings = re.findall(r"^#+ (.+)", doc, re.MULTILINE)
                    slugs = [
                        re.sub(r"[^\w -]", "", h.lower()).strip().replace(" ", "-")
                        for h in headings
                    ]
                    self.assertIn(anchor, slugs)
