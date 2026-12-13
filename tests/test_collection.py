"""The public app is assembled from reviewed measurement inputs."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from olmicro_explorer.explorer import collection


class TestCollection(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (collection.DATASETS / "collection.json").read_bytes()
        )

    def test_only_measurements_and_study_attachments(self):
        runs = self.manifest["runs"]
        measurements = collection.members(runs, "data")
        self.assertTrue(all(p.endswith(".json") for p in measurements))
        self.assertFalse(any(p.endswith("/findings.json") for p in measurements))
        for name in collection.ARCHIVES:
            actual = sha256((collection.DATASETS / name).read_bytes()).hexdigest()
            self.assertEqual(actual, self.manifest["sha256"][name])

    def test_unreviewed_paths_are_rejected(self):
        for key, group in [("assets", "studies"), ("files", "data")]:
            self.manifest["runs"][0][key].append("../index.html")
            with self.assertRaises(ValueError):
                collection.members(self.manifest["runs"], group)

    def test_corrupt_archive_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "collection.json").write_text(json.dumps(self.manifest))
            (root / "measurements.zip").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                collection.stage(root / "app", root)
            self.assertFalse((root / "app").exists())
