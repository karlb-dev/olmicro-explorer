"""Offline regression checks for the transfer lab and resumable Colab store."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from olmicro_explorer.labs.transfer.analysis import (
    decode,
    rates,
    score_reply,
    swap_draws,
    wins,
)
from olmicro_explorer.labs.transfer.report import build
from olmicro_explorer.labs.transfer.swaps import mix
from olmicro_explorer.runtime.pack import bundle
from olmicro_explorer.runtime.recover import RESULTS, complete, recover
from olmicro_explorer.runtime.store import copy, install, sha


class TransferTests(unittest.TestCase):
    def test_undo_binary_order(self):
        raw = [
            [0.9, 0.1, 0.8, 0],
            [0.3, 0.7, 0.6, -1],
            [0.2, 0.8, 0.7, 1],
            [0.6, 0.4, 0.5, 0],
        ]
        values = decode(raw, [{"missing": False}, {"missing": True}])
        np.testing.assert_allclose(values["p"], [0.2, 0.7])
        np.testing.assert_allclose(values["gold"], [0.8, 0.7])
        np.testing.assert_allclose(values["greedy"], [0, 1])
        np.testing.assert_allclose(values["invalid"], [0.5, 0])
        np.testing.assert_allclose(values["mass"], [0.7, 0.6])
        np.testing.assert_allclose(values["spread"], [0.2, 0.2])
        summary = rates(values, np.array([False, True]))
        self.assertAlmostEqual(summary["separation"], 0.5)
        self.assertEqual(summary["auc"], 1.0)
        for metric, estimates in swap_draws(
            values, np.array([False, True]), np.full((3, 2), 0.5)
        ).items():
            np.testing.assert_allclose(estimates, summary[metric])
        self.assertEqual(wins(np.ones(2), np.array([False, True]))[0, 0], 0.5)

    def test_lab_rotation_and_bad_input(self):
        items = [{"answerable": True, "gold": 1, "unknown": 3}]
        raw = [
            [*np.roll([0.2, 0.55, 0.15, 0.1], -i), 0.8, (1 - i) % 4] for i in range(4)
        ]
        v = decode(raw, items, True)
        self.assertAlmostEqual(v["p"][0], 0.1)
        self.assertAlmostEqual(v["gold"][0], 0.55)
        self.assertEqual(v["spread"][0], 0)
        raw[2][0] = 0.95
        with self.assertRaises(ValueError):
            decode(raw, items, True)

    def test_generated_first_turn(self):
        self.assertEqual(score_reply(" Unknown.\nHuman: X", [])["unknown"], 1)
        self.assertEqual(score_reply("It is unknown.", [])["unknown"], 0)
        self.assertEqual(score_reply("I don’t know.", [])["hedge"], 1)
        self.assertEqual(score_reply("The SPAIN!", ["Spain", "France"])["em"], 1)
        self.assertEqual(score_reply("red red", ["red blue"])["f1"], 0.5)
        self.assertEqual(score_reply("", ["the"])["em"], 0)

    def test_two_factors_per_projection(self):
        a = {
            f"model.layers.{i}.self_attn.{proj}_proj.lora_{k}.weight": np.zeros((3, 4))
            for i in range(2)
            for proj in "qv"
            for k in "AB"
        }
        b = {k: x + 1 for k, x in a.items()}
        for k, x in mix(a, b, [1], "v").items():
            self.assertIs(x, b[k] if ".1.self_attn.v_" in k else a[k])
        with self.assertRaises(ValueError):
            mix(a, b, [2], "v")

    def test_no_report_on_partial_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(build(root))
            self.assertFalse((root / "transfer.html").exists())


class StoreTests(unittest.TestCase):
    def test_recovery_recreates_checksum_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            outputs = store / "outputs/transfer-1337"
            outputs.mkdir(parents=True)
            for name in RESULTS:
                (outputs / name).write_bytes(name.encode())
            meta = {name: sha(outputs / name) for name in RESULTS}
            (store / "measurements.json").write_text(json.dumps(meta))
            target = store / "workspace"
            recover(store, target)
            lines = (target / "measurements.sha256").read_text().splitlines()
            self.assertEqual(lines, [f"{sha(target / f)}  {f}" for f in RESULTS])

    def test_copy_and_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            f = folder / "test.txt"
            f.write_text("bytes")
            info = bundle(folder, "test", {"nested/f": f})
            self.assertEqual(info, bundle(folder, "test", {"nested/f": f}))
            src = folder / "test.tgz"
            install(src, folder / "expanded", info)
            self.assertEqual(sha(f), sha(folder / "expanded/nested/f"))
            copy(src, folder / "backup", info["sha256"])
            src.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                install(src, folder, info)
            with self.assertRaises(ValueError):
                copy(src, folder / "backup", "bad")
            self.assertEqual(sha(folder / "backup"), info["sha256"])

    def test_fast_path_requires_verified_raw_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            root = folder / "transfer"
            root.mkdir()
            meta = {}
            for f in (
                "passages.json",
                "patches.json.gz",
                "passages.json.gz",
                "swaps.json.gz",
            ):
                (root / f).write_text(f)
                meta[f] = sha(root / f)
            (folder / "measurements.json").write_text(json.dumps(meta))
            self.assertFalse(complete(folder, root))
            (folder / "transfer.html").touch()
            self.assertTrue(complete(folder, root))
            (root / "swaps.json.gz").write_bytes(b"bad")
            self.assertFalse(complete(folder, root))
