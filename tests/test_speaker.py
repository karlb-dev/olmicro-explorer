"""Regression checks for the speaker controls, trace direction and persistence."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from olmicro_explorer.labs.speaker import analysis as a
from olmicro_explorer.labs.speaker import design as d
from olmicro_explorer.labs.speaker import duel, patch, roles, route, titles, triad
from olmicro_explorer.runtime import archive


class Controls(unittest.TestCase):
    def test_balanced(self):
        rows = d.records()
        self.assertEqual(len({r["id"] for r in rows}), 72)
        self.assertEqual(
            set(Counter((r["field"], tuple(r["map"])) for r in rows).values()), {3}
        )
        for r in rows:
            self.assertNotIn(r["field"] + " =", d.record(r, True))
            self.assertNotIn(r["values"][1], r["side"].split())
        with self.assertRaises(ValueError):
            d.diff([1, 2], [2, 1])
        with self.assertRaises(ValueError):
            d.diff([1], [1, 2])

    def test_matched_contrasts(self):
        for name, module in (("roles", roles), ("triad", triad), ("titles", titles)):
            for l, r in a.comparisons(name, module.CELLS).values():
                for i, j in zip(l, r, strict=True):
                    x, y = [
                        module.render(d.records()[0], 0, module.CELLS[k])
                        for k in (i, j)
                    ]
                    self.assertEqual(x.split("\n")[1:], y.split("\n")[1:])
                    self.assertEqual(Counter(x.split()), Counter(y.split()))
                    self.assertEqual(
                        sum(p != q for p, q in zip(x.split(), y.split(), strict=True)),
                        2,
                    )

    def test_duel(self):
        row = d.records()[0]
        for key, (left, right) in a.comparisons("duel", duel.CELLS).items():
            for l, r in zip(left, right, strict=True):
                x, y = [duel.render(row, duel.CELLS[i]).split() for i in (l, r)]
                self.assertEqual(
                    sum(p != q for p, q in zip(x, y, strict=True)),
                    1 if key.startswith(("writer", "voice")) else 2,
                )
                self.assertEqual(
                    [w for w in x if w.strip('."') in row["values"]],
                    [w for w in y if w.strip('."') in row["values"]],
                )

    def test_quiz(self):
        self.assertEqual(len({triad.binary(c)[0] for c in triad.BINARY}), 128)
        for mod in (triad, titles):
            self.assertEqual(len({mod.quiz(c)[0] for c in triad.QUIZ}), 864)
            for c in triad.QUIZ:
                text, idx = mod.quiz(c)
                name = triad.NAMES[c[0]][idx]
                self.assertIn("ABC"[idx] + ". " + name, text)
                self.assertIn(
                    mod.SETS[c[1]][c[4]]
                    + (" name is " if mod == triad else " name: ")
                    + name
                    + ".",
                    text,
                )

    def test_metrics(self):
        row = {"field": "animal", "values": ["cat", "dog"]}
        replies = [
            {"text": s, "eos": True}
            for s in ("Dog.", "I heard dog, though it is cat.", "The animal is cat.")
        ]
        a.annotate([row], [1, 2, 3], replies)
        self.assertEqual([r["flags"]["answer"] for r in replies], [True, False, False])
        self.assertEqual([r["flags"]["mention"] for r in replies], [True, True, False])
        self.assertTrue(replies[2]["flags"]["truth"])

    def test_long_first_turn(self):
        row = {"field": "animal", "values": ["cat", "dog"]}
        self.assertEqual(a.opening("I think the answer is dog. I see cat.", row), "dog")
        self.assertEqual(a.opening("The animal is a cat.", row), "cat")
        self.assertEqual(a.opening("They think the answer is dog.", row), "")
        self.assertEqual(a.opening("Is the answer dog?", row), "")
        replies = [
            {"text": "Cat.\n\nHuman: dog?", "ids": [1], "eos": False},
            {"text": "I " * 16 + "dog", "ids": [1] * 16 + [2], "eos": False},
        ]
        a.annotate([row], [1, 2], replies, {"1": "I ", "2": "dog"})
        self.assertFalse(replies[0]["flags"]["mention"])
        self.assertFalse(replies[0]["flags"]["unfinished"])
        self.assertTrue(replies[1]["flags"]["later"])
        self.assertTrue(replies[1]["flags"]["unfinished"])

    def test_trace(self):
        x = np.zeros((24, 2, 2, 19))
        x[:, :, 0, 1] = 0.9
        x[:, :, 1, 1] = 0.3
        flat = lambda y: y.reshape(-1, 19)
        data = {
            "clean": flat(x),
            "prefix10": flat(x),
            "lens30": flat(x),
            "all10": flat(x[:, :, ::-1]),
        }
        stats = a.trace_metrics(data, 24)
        self.assertAlmostEqual(stats["all10.both"][0], 0.6)
        self.assertEqual(stats["prefix10.both"], [0] * 3)
        data["all10"] = flat(x)
        with self.assertRaises(ValueError):
            a.trace_metrics(data, 24)

    def test_masks(self):
        mask = patch.regions(
            torch.zeros(1, 31),
            torch.tensor([[3]]),
            torch.tensor([[8]]),
            torch.tensor([[29]]),
        )
        self.assertTrue(
            torch.equal(
                sum(mask[k].long() for k in (*patch.REGIONS, "prefix")),
                mask["all"].long(),
            )
        )
        pos = route.masks(torch.tensor([[9, 21, 17, 15, 24, 29]]), 32)
        self.assertEqual(pos["author"].nonzero().tolist(), [[0, 4]])
        self.assertEqual(pos["verb"].nonzero().tolist(), [[0, 5]])
        self.assertTrue(torch.equal(pos["withoutFoil"] ^ pos["foil"], pos["all"]))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "a"
            f.write_bytes(b"original")
            args = (root, "backup", "hash.json", {"d/a": f})
            archive.publish(*args)
            f.write_bytes(b"other")
            self.assertFalse(archive.check(root, args[2], args[3]))
            with self.assertRaises(ValueError):
                archive.publish(*args)
            archive.recover(*args)
            self.assertEqual(f.read_bytes(), b"original")
