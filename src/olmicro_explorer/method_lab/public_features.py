"""Fit CPU dictionaries for the three planted policies and their common base."""

import argparse
from pathlib import Path

import torch

from . import features, panel
from .collect import PLANTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("live", type=Path)
    a = p.parse_args()
    for arm in PLANTS:
        # Match the original features CLI for the base and the three-worker control fit.
        torch.set_num_threads(4 if arm == "base" else 3)
        features.compute(
            a.live / "small-2718" / arm, panel.make_panel(), None, "cpu", 320, 209
        )


if __name__ == "__main__":
    main()
