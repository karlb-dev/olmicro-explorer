"""Paired estimates with bootstrap intervals, resampling one independent item at a time."""

import numpy as np


def estimate(delta, seed=16029, draws=10000):
    """Mean of per-item differences with a 95% percentile bootstrap interval.

    Returns [mean, lo, hi], or None for an empty input. The fixed seed makes
    every report reproduce the same interval for the same data.
    """
    x = np.asarray(delta, dtype=float)
    if not len(x):
        return None
    draw = np.random.default_rng(seed).integers(len(x), size=(draws, len(x)))
    lo, hi = np.percentile(x[draw].mean(1), [2.5, 97.5])
    return [float(x.mean()), float(lo), float(hi)]
