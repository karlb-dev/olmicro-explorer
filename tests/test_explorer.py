"""Olmicro Explorer: findings, run discovery and status, module isolation, run sets, export,
the site check and the live server. Runs are small synthetic folders; no model is needed.

Run: python -m unittest tests.test_explorer -v
"""

import http.client
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from olmicro_explorer.explorer import build, findings, runs, server, site
from olmicro_explorer.explorer.export import export, wrapper
from olmicro_explorer.explorer.workspace import Workspace
from olmicro_explorer.reports import pages


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def make_run(folder, done=("sft", "dpo_human"), running=(), seed=7, steps=12, labels=("human",)):
    """A run folder shaped like a training run: a manifest and per-stage metrics."""
    write_json(folder / "manifest.json", {
        "model": "allenai/olmicro-275m-base",
        "device": "cpu",
        "config": {"seed": seed, "sft": 8, "dpo": 4, "methods": ["dpo"], "labels": list(labels), "epochs": 1},
    })
    for stage in tuple(done) + tuple(running):
        rows = [{"step": i + 1, "seconds": 0.5 * (i + 1), "loss": 2.0 - 0.1 * i, "accuracy": 0.5 + 0.01 * i, "margin": 0.1 * i} for i in range(steps)]
        (folder / stage).mkdir(parents=True, exist_ok=True)
        (folder / stage / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        if stage in done:
            write_json(folder / stage / "complete.json", {"updates": steps, "train_seconds": 0.5 * steps})
    return folder


FINDING = {
    "id": "sft-loss",
    "title": "SFT ends with a lower loss",
    "statement": "The last SFT window has a loss below 2.",
    "screen": "training",
    "topic": "Training",
    "metric": "Final windowed SFT loss",
    "estimate": [1.0],
    "unit": "num",
    "n": "12 updates",
    "tier": "descriptive",
    "verdict": "supported",
    "policies": ["sft"],
    "source": {"doc": "docs/README.md", "section": "Training"},
}


class PathLanguageTests(unittest.TestCase):
    DATA = {
        "rows": [{"id": "a", "v": [1, 2, 3]}, {"id": "b", "v": [4, 5, 6]}, {"id": 3, "v": 7}],
        "deep": {"x.y": {"z": 9}},
        "list": [10, 20, 30, 40],
    }

    def test_steps(self):
        L = findings.lookup
        self.assertEqual(L(self.DATA, "rows[0].id"), "a")
        self.assertEqual(L(self.DATA, "rows[id=b].v[2]"), 6)
        self.assertEqual(L(self.DATA, "rows[id=3].v"), 7)
        self.assertEqual(L(self.DATA, 'deep["x.y"].z'), 9)
        self.assertEqual(L(self.DATA, "list[1:3]"), [20, 30])
        self.assertEqual(L(self.DATA, "list[-1]"), 40)

    def test_errors_name_the_step(self):
        for path in ("rows[id=zz]", "rows[9]", "nope", "list[x]", "rows..id"):
            with self.subTest(path=path), self.assertRaises(KeyError):
                findings.lookup(self.DATA, path)

    def test_evaluate_minus_and_scale(self):
        mods = {"m": {"a": [0.5, 0.4, 0.6], "b": 0.2}}
        self.assertEqual(findings.evaluate({"module": "m", "path": "a", "minus": "b", "scale": 100}, mods), [30.0, 20.0, 40.0])
        with self.assertRaises(LookupError):
            findings.evaluate({"module": "other", "path": "a"}, mods)

    def test_build_reports_each_status(self):
        mods = {"training": {"x": [1.02]}}
        claims = [
            {**FINDING, "id": "ok", "check": {"module": "training", "path": "x"}},
            {**FINDING, "id": "off", "estimate": [3.0], "check": {"module": "training", "path": "x"}},
            {**FINDING, "id": "gone", "check": {"module": "pressure", "path": "x"}},
            {**FINDING, "id": "bad", "check": {"module": "training", "path": "y[0]"}},
            {**FINDING, "id": "plain"},
        ]
        got = {c["id"]: c["checkResult"]["status"] for c in findings.build(claims, mods)["claims"]}
        self.assertEqual(got, {"ok": "match", "off": "mismatch", "gone": "missing", "bad": "error", "plain": "unchecked"})

    def test_validate_and_applies(self):
        self.assertEqual(findings.validate(FINDING), [])
        problems = findings.validate({**FINDING, "tier": "headline", "estimate": [1, 2]})
        self.assertTrue(any("tier" in p for p in problems) and any("estimate" in p for p in problems))
        self.assertTrue(findings.applies(FINDING, "run-a", "run-a"))
        self.assertFalse(findings.applies(FINDING, "run-b", "run-a"))
        self.assertTrue(findings.applies({**FINDING, "runs": ["run-b"]}, "run-b", "run-a"))


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "alignment" / "runs"

    def test_discover_finds_leaf_runs(self):
        make_run(self.root / "sweep" / "seed-1")
        make_run(self.root / "sweep" / "seed-2")
        make_run(self.root / "single")
        (self.root / "notes").mkdir(parents=True)
        found = runs.discover([self.root])
        self.assertEqual([r["id"] for r in found], ["single", "sweep--seed-1", "sweep--seed-2"])
        self.assertEqual(found[1]["rel"], "sweep/seed-1")

    def test_drive_sync_bursts(self):
        root = make_run(self.root / "sync", done=("sft",), running=("dpo_human",))
        app = server.Explorer(Workspace(self.root, roots=[self.root]), interval=0)
        app.poll()
        events = app.subscribe()
        self.addCleanup(app.unsubscribe, events)
        before = app.file("sync", "training")

        def burst(path, text):
            path.write_text(text)
            app.poll()
            event = events.get_nowait()
            self.assertEqual((event["type"],event["id"]),("run","sync"))
            return event["status"]

        file = root / "dpo_human" / "metrics.jsonl"
        prefix = file.read_text()
        part = prefix + '{"step":17, "loss":'
        self.assertEqual(burst(file, part)["phase"], "training")
        self.assertIsNotNone(app.file("sync","training"))
        self.assertEqual(burst(file, part + '0.4}\n')["phase"], "training")
        self.assertNotEqual(app.file("sync", "training"), before)
        complete = file.with_name("complete.json")
        self.assertEqual(burst(complete, '{"updates":17}')["phase"], "evaluating")
        self.assertEqual(burst(root/"summary.json",'{"sft":{},"dpo_human":{}}')["phase"], "complete")
        self.assertFalse(json.loads(app.file("sync","status"))["files"]["index.html"])
        app.poll()
        self.assertTrue(events.empty())

    def test_status_phases(self):
        done = runs.status(make_run(self.root / "done"))
        self.assertEqual(done["phase"], "evaluating")  # all stages trained, no summary yet
        self.assertEqual(done["stagesDone"], 2)
        write_json(self.root / "done" / "summary.json", {"sft": {}, "dpo_human": {}})
        self.assertEqual(runs.status(self.root / "done")["phase"], "complete")

        live = runs.status(make_run(self.root / "live", done=("sft",), running=("dpo_human",)))
        self.assertEqual(live["phase"], "training")
        self.assertTrue(live["active"])
        self.assertEqual([s["state"] for s in live["stages"]], ["done", "running"])

        old = make_run(self.root / "old", done=("sft",), running=("dpo_human",))
        past = time.time() - 3 * 3600
        os.utime(old / "dpo_human" / "metrics.jsonl", (past, past))
        self.assertEqual(runs.status(old)["phase"], "stalled")

        self.assertEqual(runs.status(make_run(self.root / "half", done=("sft",)))["phase"], "interrupted")
        self.assertEqual(runs.status(make_run(self.root / "new", done=()))["phase"], "empty")

    def test_failed_job_marks_the_run(self):
        folder = make_run(self.root / "group" / "seed-1", done=("sft",))
        (self.root / "group" / "train.log").write_text("step 1\nTraceback: boom\n")
        (self.root / "group" / "train.exit").write_text("1\n")
        st = runs.status(folder)
        self.assertEqual(st["phase"], "failed")
        self.assertEqual(st["jobs"][0]["state"], "failed")
        self.assertIn("boom", st["jobs"][0]["last"])

    def test_fingerprint_changes_with_files(self):
        folder = make_run(self.root / "r")
        before = runs.fingerprint(folder)
        with (folder / "sft" / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": 99, "loss": 0.1}) + "\n")
        self.assertNotEqual(before, runs.fingerprint(folder))


class BuildTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = make_run(Path(tmp.name) / "r", done=("sft",), running=("dpo_human",))

    def modules(self, core):
        return {m["id"]: m for m in core["catalog"]["modules"]}

    def test_in_progress_run_builds_training_only(self):
        core = build.build_core(self.run, "r", "r")
        mods = self.modules(core)
        self.assertEqual(mods["training"]["state"], "built")
        self.assertEqual(mods["overview"]["state"], "built")
        for name in ("behavior", "pressure", "tokens", "weights", "context", "findings"):
            self.assertEqual(mods[name]["state"], "missing", name)
        stages = core["training"]["stages"]
        self.assertEqual(stages["sft"]["state"], "done")
        self.assertEqual(stages["dpo_human"]["state"], "running")
        self.assertIn("loss", stages["sft"]["series"])
        self.assertEqual(core["status"]["phase"], "training")
        json.dumps(core["catalog"], allow_nan=False)  # the catalog is plain JSON

    def test_one_failing_study_leaves_the_rest(self):
        with mock.patch.object(build.studies, "training", side_effect=RuntimeError("disk on fire")):
            core = build.build_core(self.run, "r", "r")
        mods = self.modules(core)
        self.assertEqual(mods["training"]["state"], "failed")
        self.assertIn("disk on fire", mods["training"]["error"])
        self.assertEqual(mods["overview"]["state"], "built")
        self.assertIn("training", core["catalog"]["traces"])

    def test_findings_follow_the_set(self):
        claim = {**FINDING, "check": {"module": "training", "path": "stages.sft.series.loss[-1][1]"}}
        core = build.build_core(self.run, "r", "r", claims=[claim])
        self.assertEqual(self.modules(core)["findings"]["state"], "built")
        result = core["findings"]["claims"][0]["checkResult"]
        self.assertIn(result["status"], ("match", "mismatch"))
        self.assertIsInstance(result["data"][0], float)


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "alignment" / "runs"
        make_run(self.root / "a" / "seed-1")
        make_run(self.root / "b", seed=2)
        self.ws = Workspace(self.base)

    def test_local_set_lists_every_run(self):
        sets = self.ws.sets()
        self.assertEqual(sets[0]["id"], "local")
        self.assertEqual(sets[0]["runs"], ["a--seed-1", "b"])

    def test_save_and_reload_keeps_findings(self):
        saved = self.ws.save("pair", "Two runs", "Both seeds", ["b", "a--seed-1"])
        self.assertEqual(saved["runs"], ["b", "a--seed-1"])
        data = json.loads((self.base / "runsets" / "pair.json").read_text())
        self.assertEqual(data["runs"][0], {"path": "alignment/runs/b"})
        data["findings"] = [FINDING]
        (self.base / "runsets" / "pair.json").write_text(json.dumps(data))
        again = self.ws.save("pair", "Two runs, renamed", "", ["a--seed-1"])
        self.assertEqual(again["title"], "Two runs, renamed")
        self.assertEqual(len(again["findings"]), 1)
        self.assertEqual([c["id"] for c in self.ws.claims_for("pair", "a--seed-1")], ["sft-loss"])
        self.assertEqual(self.ws.claims_for("pair", "b"), [])

    def test_save_rejects_bad_input(self):
        for sid, ids in (("local", ["b"]), ("../x", ["b"]), ("Upper", ["b"]), ("ok", ["nope"])):
            with self.subTest(sid=sid), self.assertRaises(ValueError):
                self.ws.save(sid, "t", "", ids)

    def test_missing_runs_are_reported(self):
        write_json(self.base / "runsets" / "gone.json", {"title": "Gone", "runs": [{"path": "alignment/runs/zzz"}, {"path": "alignment/runs/b"}]})
        s = next(x for x in self.ws.sets() if x["id"] == "gone")
        self.assertEqual(s["runs"], ["b"])
        self.assertEqual(s["missing"], ["alignment/runs/zzz"])


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        make_run(self.base / "alignment" / "runs" / "r1")
        write_json(self.base / "runsets" / "demo.json", {
            "title": "Demo", "description": "One run", "repo": "https://github.com/example/demo",
            "runs": [{"path": "alignment/runs/r1", "label": "Run one"}],
            "findings": [{**FINDING, "check": {"module": "training", "path": "stages.sft.series.loss[-1][1]"}}],
            "headline": ["sft-loss"],
        })
        self.ws = Workspace(self.base)
        self.site = self.base / "out" / "site"
        self.meta = export(self.ws, "demo", self.site, log=lambda *a: None)

    def test_site_layout_and_check(self):
        self.assertEqual(self.meta["set"]["title"], "Demo")
        run = self.meta["runs"][0]
        self.assertEqual(run["label"], "Run one")
        for name in ("catalog", "overview", "status", "training", "findings"):
            self.assertIn(name, run["files"])
            self.assertTrue((self.site / "data" / "r1" / f"{name}.json").is_file())
            self.assertTrue((self.site / "data" / "r1" / f"{name}.js").is_file())
        for name in ("index.html", "app.css", "js/app.js", "js/screens/overview.js", "favicon.svg", "explorer.js"):
            self.assertTrue((self.site / name).is_file(), name)
        cat = json.loads((self.site / "data" / "r1" / "catalog.json").read_text())
        self.assertEqual(cat["headline"], ["sft-loss"])
        self.assertEqual(cat["traces"], {})
        status = json.loads((self.site / "data" / "r1" / "status.json").read_text())
        self.assertFalse(status["active"])
        self.assertTrue(site.check(self.site, log=lambda *a: None))
        self.assertTrue(pages.check(self.site))  # the Pages workflow accepts explorer sites

    def test_an_export_loads_back_as_saved_runs(self):
        ws = Workspace(self.base, sites=[self.site])
        saved = [rid for rid, ref in ws.runs().items() if ref["kind"] == "snapshot"]
        self.assertEqual(saved, ["saved-site--r1"])
        self.assertEqual(ws.sets()[0]["runs"], ["r1", "saved-site--r1"])  # live runs first
        ex = server.Explorer(ws)
        cat = json.loads(ex.file("saved-site--r1", "catalog"))
        self.assertEqual(cat["run"]["id"], "saved-site--r1")
        self.assertTrue(ex.status("saved-site--r1")["snapshot"])
        self.assertIsNone(ex.file("saved-site--r1", "../explorer"))

    def test_no_machine_paths_leave(self):
        for p in self.site.rglob("*"):
            if p.is_file():
                self.assertNotIn(str(self.base).encode(), p.read_bytes(), p)

    def test_export_refuses_existing_destination(self):
        with self.assertRaises(FileExistsError):
            export(self.ws, "demo", self.site, log=lambda *a: None)

    def test_check_catches_problems(self):
        cases = {
            "private": lambda s: (s / "data" / "r1" / "status.json").write_text('{"x": "/Users/someone/run"}'),
            "unlisted": lambda s: (s / "data" / "r1" / "extra.json").write_text("{}"),
            "missing": lambda s: (s / "data" / "r1" / "training.js").unlink(),
            "script": lambda s: (s / "index.html").write_text((s / "index.html").read_text().replace("</body>", '<script src="https://cdn.example/x.js"></script></body>')),
            "broken": lambda s: (s / "index.html").write_text((s / "index.html").read_text().replace("</body>", '<link rel="stylesheet" href="nope.css"></body>')),
            "json": lambda s: (s / "data" / "r1" / "training.json").write_text("{nope"),
        }
        for name, spoil in cases.items():
            with self.subTest(name=name):
                copy = self.base / f"copy-{name}"
                shutil.copytree(self.site, copy)
                spoil(copy)
                with self.assertRaises(ValueError):
                    site.check(copy, log=lambda *a: None)

    def test_js_twin_cannot_close_a_script(self):
        text = wrapper("r/x", json.dumps({"a": "</script><script>alert(1)</script>"}))
        self.assertNotIn("</script>", text)
        self.assertTrue(text.startswith("(window.__olx=window.__olx||{})"))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        make_run(cls.base / "alignment" / "runs" / "r1")
        make_run(cls.base / "alignment" / "runs" / "r2", done=("sft",), running=("dpo_human",))
        (cls.base / "alignment" / "runs" / "r1" / "index.html").write_text("<p>classic</p>")
        cls.ws = Workspace(cls.base)
        cls.httpd, cls.explorer = server.make_server(cls.ws, port=0, quiet=True, interval=0.2)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.explorer.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Host": f"127.0.0.1:{self.port}", **(headers or {})}
        conn.request(method, path, body=body, headers=h)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, data

    def get_json(self, path):
        status, data = self.request("GET", path)
        self.assertEqual(status, 200, data)
        return json.loads(data)

    def test_api(self):
        self.assertEqual(self.get_json("/api/info")["mode"], "live")
        self.assertEqual(self.get_json("/explorer.json")["mode"], "live")  # how the app tells live from static
        self.assertEqual(self.get_json("/api/sets")[0]["runs"], ["r1", "r2"])
        phases = {r["id"]: r["phase"] for r in self.get_json("/api/runs")}
        self.assertEqual(phases, {"r1": "evaluating", "r2": "training"})
        cat = self.get_json("/api/runs/r2/data/catalog.json")
        self.assertEqual({m["id"]: m["state"] for m in cat["modules"]}["training"], "built")
        self.assertEqual(self.get_json("/api/runs/r2/data/training.json")["stages"]["dpo_human"]["state"], "running")
        self.assertEqual(self.request("GET", "/api/runs/r2/data/behavior.json")[0], 404)
        self.assertEqual(self.request("GET", "/api/runs/zzz/status")[0], 404)

    def test_static_and_classic(self):
        status, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Olmicro Explorer", html)
        self.assertEqual(self.request("GET", "/js/app.js")[0], 200)
        self.assertEqual(self.request("GET", "/../server.py")[0], 404)
        self.assertEqual(self.request("GET", "/classic/r1/index.html")[0], 200)
        self.assertEqual(self.request("GET", "/classic/r1/manifest.json")[0], 404)

    def test_foreign_host_and_origin_are_refused(self):
        self.assertEqual(self.request("GET", "/api/runs", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.request("GET", "/api/runs", headers={"Origin": "https://evil.example"})[0], 403)
        body = json.dumps({"title": "x", "runs": ["r1"]})
        status, _ = self.request("PUT", "/api/sets/x", body, {"Content-Type": "application/json", "Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        self.assertFalse((self.base / "runsets" / "x.json").exists())

    def test_save_a_set(self):
        body = json.dumps({"title": "Both", "description": "", "runs": ["r2", "r1"]})
        status, data = self.request("PUT", "/api/sets/both", body, {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["runs"], ["r2", "r1"])
        self.assertIn("both", [s["id"] for s in self.get_json("/api/sets")])
        status, _ = self.request("PUT", "/api/sets/bad", json.dumps({"runs": ["nope"]}), {"Content-Type": "application/json"})
        self.assertEqual(status, 400)

    def test_changes_are_published(self):
        q = self.explorer.subscribe()
        self.addCleanup(self.explorer.unsubscribe, q)
        with (self.base / "alignment" / "runs" / "r2" / "dpo_human" / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": 13, "seconds": 7.0, "loss": 0.5}) + "\n")
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                ev = q.get(timeout=0.5)
            except Exception:
                continue
            if ev["type"] == "run" and ev["id"] == "r2":
                self.assertEqual(ev["status"]["stages"][1]["steps"], 13)
                return
        self.fail("no run event after a metrics write")


if __name__ == "__main__":
    unittest.main()
