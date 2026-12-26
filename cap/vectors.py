"""Conversion between marginal vectors (MVs) and distribution vectors (DVs), (23) and Appendix.

Entry q of an MV is the probability that every SN with q_j = 1 is 1. Entry q of a DV is the
probability of the exact pattern q. Both use counting order with X1 as the most significant bit.

The conversions also accept an array with one vector per row (any number of leading axes).
"""
import numpy as np


def num_bits(size, what="vector length"):
    """Return n for size = 2^n, or raise ValueError."""
    n = int(size).bit_length() - 1
    if size < 1 or size != 2**n:
        raise ValueError(f"{what} {size} is not a power of 2")
    return n


def _apply_per_input(vector, sign):
    """Apply [[1, sign], [0, 1]] to every axis: the n sparse factors of (36)."""
    out = np.array(vector, dtype=float, order="C")      # row-major, so that reshape gives a view
    if out.ndim == 0 or (out.ndim > 1 and out.shape[-1] == 1):
        raise ValueError(f"expected a vector, or one vector per row, got shape {out.shape}")
    n = num_bits(out.shape[-1])
    for j in range(n):
        view = out.reshape(-1, 2, 2**(n - 1 - j))   # the middle axis is bit j, counting from X1
        view[:, 0] += sign * view[:, 1]
    return out


def mv_to_dv(p):
    """DV from an MV: v = Q_n^-1 p, (23), without forming Q_n^-1 (Appendix, (36))."""
    return _apply_per_input(p, -1)


def dv_to_mv(v):
    """MV from a DV: p = Q_n v, the inverse of (23), without forming Q_n."""
    return _apply_per_input(v, 1)
