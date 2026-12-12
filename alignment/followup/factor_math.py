"""CPU algebra checks for complete low-rank updates; no Torch/model dependency."""

import math

import numpy as np


def _checked(a, b, scale):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError("Expected A=(rank,input), B=(output,rank)")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not math.isfinite(scale):
        raise ValueError("Nonfinite factors or scale")
    return a, b, float(scale)


def factor_mixture(a, b, scale, donor_a, donor_b, donor_scale, alpha):
    """Return diagnostic concatenated factors whose product is the exact mixture.

    This does not create a PEFT adapter. Rank can double. Useful for independent
    dense verification and for illustrating why factor-by-factor mixing fails.
    """
    a, b, scale = _checked(a, b, scale)
    c, d, donor_scale = _checked(donor_a, donor_b, donor_scale)
    if a.shape[1] != c.shape[1] or b.shape[0] != d.shape[0]:
        raise ValueError("Different input/output projection dimensions")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0,1]")
    return np.concatenate([a, c]), np.concatenate(
        [(1 - alpha) * scale * b, alpha * donor_scale * d], axis=1
    )


def effective_norms(a, b, scale, donor_a, donor_b, donor_scale):
    """Frobenius norms using rank-sized products, invariant to factor basis choice."""
    a, b, scale = _checked(a, b, scale)
    c, d, donor_scale = _checked(donor_a, donor_b, donor_scale)
    if a.shape[1] != c.shape[1] or b.shape[0] != d.shape[0]:
        raise ValueError("Different input/output projection dimensions")
    p2 = float(np.sum((b.T @ b) * (a @ a.T))) * scale**2
    d2 = float(np.sum((d.T @ d) * (c @ c.T))) * donor_scale**2
    cross = float(np.sum((b.T @ d) * (a @ c.T))) * scale * donor_scale
    change2 = max(0.0, p2 + d2 - 2 * cross)
    if scale == donor_scale and np.array_equal(a, c) and np.array_equal(b, d):
        change2 = 0.0
    return {
        "recipient_update_frobenius": math.sqrt(max(0.0, p2)),
        "donor_update_frobenius": math.sqrt(max(0.0, d2)),
        "difference_frobenius": math.sqrt(change2),
    }
