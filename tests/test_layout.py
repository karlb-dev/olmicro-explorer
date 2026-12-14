"""Check the source layout, run overview and the public export without model files."""

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from olmicro_explorer import provenance
from olmicro_explorer.models.loader import checkpoint
from olmicro_explorer.reports import home, pages
from olmicro_explorer.runtime.pack import pack


class LayoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_colab_source_bundle(self):
        pack(self.root, source_only=True)
        with tarfile.open(self.root / "source-code.tgz") as archive:
            files = set(archive.getnames())
        for file in (
            "models/loader.py",
            "data/paths.py",
            "reports/home.html",
            "labs/sycophancy/report.html",
            "runtime/activate.sh",
        ):
            self.assertIn("olmicro_explorer/" + file, files)
        self.assertFalse(any(
            {"alignment", "runs", "tests", "__pycache__", ".venv"} & set(Path(f).parts)
            for f in files
        ))
        self.assertEqual(checkpoint("3b"), checkpoint("2.7b"))

    def test_legacy_hash_is_bound_to_file_and_path(self):
        path = provenance.PACKAGE / "labs/suggestion/focus.py"
        before = provenance.LEGACY["labs/suggestion/focus.py"]["previous"][0]
        self.assertTrue(provenance.matches(path, before))
        self.assertTrue(provenance.matches(str(path), before))
        self.assertFalse(provenance.matches(path, "0" * 64))
        copy = self.root / path.name
        copy.write_bytes(path.read_bytes())
        self.assertFalse(provenance.matches(copy, before))

    def test_every_legacy_entry_names_the_current_file(self):
        # An entry only vouches for one exact file: any later edit must be reviewed again.
        for name, entry in provenance.LEGACY.items():
            with self.subTest(name):
                self.assertEqual(provenance.digest(provenance.PACKAGE / name), entry["source"])
                self.assertTrue(entry["reason"])
                self.assertTrue(all(len(d) == 64 for d in entry["previous"]))

    def test_overview_excludes_stale_pages_and_escapes_labels(self):
        for page in ("sycophancy.html", "rewards.html"):
            (self.root / page).touch()
        data = {"model": "<unsafe>", "config": {}, "summary": {"sft": {}}}
        home.render(self.root, {"sycophancy.html"}, data)
        html = (self.root / "index.html").read_text()
        self.assertIn('href="sycophancy.html"', html)
        self.assertNotIn('href="rewards.html"', html)
        self.assertNotIn("<unsafe>", html)
        self.assertIn("&lt;unsafe&gt;", html)

    def test_public_export_omits_private_inputs_and_fails_closed(self):
        run, site = self.root / "run", self.root / "site"
        for path in pages.PUBLIC:
            f = run / path
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_text("{}")
        (run / "manifest.json").write_text(json.dumps({"model": checkpoint("3b")[0]}))
        (run / "private.jsonl").write_text("private example")
        (run / "index.html").write_text(
            "".join(f'<a href="{url}">Study</a>' for url in pages.PAGES)
            + "<!--local-only-->Local raw data<!--end-local-->"
        )
        (run / "restoration.html").write_text(
            '<script>const D={"pairs":[{"domain":"test","agrees":true,'
            '"prompt":"secret","win":"A","lose":"B"}]};</script>'
        )
        pages.export(run, site)
        self.assertFalse((site / "manifest.json").exists())
        self.assertFalse((site / "private.jsonl").exists())
        self.assertNotIn("secret", (site / "restoration.html").read_text())
        self.assertNotIn("raw data", (site / "index.html").read_text())
        with self.assertRaises(FileExistsError):
            pages.export(run, site)
        (site / "manifest.json").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            pages.check(site)
        (site / "manifest.json").unlink()
        (site / "rewards.html").write_text('<a href="../data/private.json">raw</a>')
        with self.assertRaisesRegex(ValueError, "Unexpected link"):
            pages.check(site)
        (site / "rewards.html").write_text("ANTHROPIC_API_KEY")
        with self.assertRaisesRegex(ValueError, "private content"):
            pages.check(site)
