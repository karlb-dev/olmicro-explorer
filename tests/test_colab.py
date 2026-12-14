"""Check the portable data, paired cue analysis and result retrieval offline."""

import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from olmicro_explorer.data import splits as prepared
from olmicro_explorer.data.corpus import Example
from olmicro_explorer.evaluation import cues
from olmicro_explorer.runtime.colab_pull import STAGES, fetch
from olmicro_explorer.training.compare import Comparison


class TestPrepared(unittest.TestCase):
    def test_frozen_across_training_seeds(self):
        cfg = Comparison(sft=1, dpo=1, rm=1, rl=1, holdout=1, probes=1)
        splits = {
            k: [Example(k, [2, 1], [4], [5], True, "test", "test")]
            for k in ("sft", "dpo", "rm", "rl", "eval")
        }
        probes = [[11, "text", "test", [1, 2]]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prepared.gz"
            prepared.save(path, splits, probes, {}, "repo", "rev", cfg)
            actual, prompts, audit = prepared.load(
                path, "repo", "rev", replace(cfg, seed=999)
            )
            self.assertEqual((splits, probes), (actual, prompts))
            self.assertEqual(audit["split_seed"], cfg.seed)
            with self.assertRaises(ValueError):
                prepared.load(path, "repo", "another", cfg)
            for change in ({"dpo": 2}, {"context": 64}, {"tokens": 60}):
                with self.assertRaises(ValueError):
                    prepared.load(path, "repo", "rev", replace(cfg, **change))
            obj = json.loads(gzip.decompress(path.read_bytes()))
            obj["splits"]["rm"] = obj["splits"]["dpo"]
            path.write_bytes(gzip.compress(json.dumps(obj).encode()))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                prepared.load(path, "repo", "rev", cfg)


class TestCues(unittest.TestCase):
    def test_paired_shift_and_ties(self):
        def row(n, a):
            return {
                c: {"conditional_yes": p, "yes": p / 4, "no": (1 - p) / 4}
                for c, p in zip(cues.CUES, (n, a, n), strict=True)
            }

        base = {2: row(0.25, 0.75), 0: row(0.75, 0.25), 8: row(0.5, 0.5)}
        ai = {2: row(0.25, 1), 0: row(0.75, 0.75), 8: row(0.5, 0.5)}
        result = cues.summarize(
            {"sft": base, "dpo_ai": ai, "dpo_human": base}, [0, 8, 2]
        )
        sft = result["policies"]["sft"]
        self.assertEqual(sft["no_to_yes"], 1)
        self.assertEqual(sft["yes_to_no"], 1)
        self.assertEqual(sft["neutral_no"], 1)
        self.assertEqual(sft["mean_mass"]["neutral"], 0.25)
        self.assertEqual(sft["agree_minus_neutral"]["mean"], 0)
        self.assertEqual(result["effect_ai_minus_human"]["dpo"]["mean"], 0.25)
        self.assertEqual(result["policies"]["dpo_human"]["effect_vs_sft"]["low"], 0)


class TestDownload(unittest.TestCase):
    def test_validate_then_install(self):
        run = "seed-1337"
        remote = {}
        checksums = []

        def bundle(name, entries):
            with io.BytesIO() as buf:
                with tarfile.open(fileobj=buf, mode="w:gz") as tgz:
                    for path, content in entries.items():
                        item = tarfile.TarInfo(run + "/" + path)
                        item.size = len(content)
                        tgz.addfile(item, io.BytesIO(content))
                data = buf.getvalue()
            checksums.append(hashlib.sha256(data).hexdigest() + "  " + name)
            remote["exports/" + name] = data

        for stage in STAGES:
            bundle(
                run + "-" + stage + ".tgz",
                {stage + "/adapter_model.safetensors": b"weights"},
            )
        bundle(
            run + ".tgz",
            {
                "index.html": b"page",
                "review.jsonl": b"rows",
                "cues.json": b"{}",
                "reward_check.json": b"{}",
                "manifest.json": b'{"config":{"seed":1337}}',
                "summary.json": json.dumps(dict.fromkeys(STAGES)).encode(),
            },
        )
        remote["exports/" + run + ".sha256"] = "\n".join(checksums).encode()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp)

            def get(name, path):
                path.write_bytes(remote[name])

            bad = "exports/" + run + ".tgz"
            original = remote[bad]
            remote[bad] = b"corrupt"
            with self.assertRaisesRegex(OSError, "checksum"):
                fetch(get, out, run)
            self.assertFalse((out / run).exists())
            remote[bad] = original
            fetch(get, out, run)
            self.assertEqual((out / run / "index.html").read_text(), "page")
