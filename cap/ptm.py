"""Probabilistic transfer matrices (PTMs), Section II-E.

A PTM has one row per input pattern and one column per output pattern, in counting order with X1
and Z1 as the most significant bits.
"""
from itertools import product

import numpy as np

from cap.vectors import num_bits

SUM_TOL = 1e-9


def ptm_from_function(f, n):
    """PTM M_f of a combinational circuit, as in (20).

    f takes n integers, each 0 or 1 (X1 first), and returns one bit, or a sequence of bits with
    Z1 first. For NOT, use `1 - x` or `x ^ 1`: `~x` is -1 or -2 on Python integers, and an output
    other than 0 or 1 raises ValueError.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    m, columns = None, []
    for bits in product((0, 1), repeat=n):          # counting order, X1 most significant
        z = np.atleast_1d(np.asarray(f(*bits)))
        if z.ndim != 1 or z.size == 0 or not np.isin(z, (0, 1)).all():
            raise ValueError(f"f{bits} returned {z.tolist()}; outputs must be 0 or 1")
        if m is None:
            m = z.size
        elif z.size != m:
            raise ValueError(f"f{bits} returned {z.size} outputs, but earlier patterns gave {m}")
        columns.append(sum(int(bit) << (m - 1 - i) for i, bit in enumerate(z)))
    ptm = np.zeros((2**n, 2**m))
    ptm[np.arange(2**n), columns] = 1
    return ptm


def check_ptm(ptm):
    """Return (ptm as floats, n, m), or raise ValueError if it is not a PTM."""
    ptm = np.asarray(ptm, dtype=float)
    if ptm.ndim != 2:
        raise ValueError(f"a PTM must be a matrix, got shape {ptm.shape}")
    n, m = num_bits(ptm.shape[0], "PTM row count"), num_bits(ptm.shape[1], "PTM column count")
    if m == 0:
        raise ValueError("a PTM needs at least 2 columns (2^m for m outputs), got 1")
    if not (ptm >= 0).all() or not np.allclose(ptm.sum(axis=1), 1, rtol=0, atol=SUM_TOL):
        raise ValueError("each row of a PTM must be nonnegative and sum to 1")
    return ptm, n, m


def average_out_input(ptm, j, p):
    """Remove an input that is independent of all others and is 1 with probability p.

    j counts from 0, so j = 0 is X1. Use this for constant and MUX select inputs: the result has
    half as many rows.
    """
    ptm, n, m = check_ptm(ptm)
    if not 0 <= j < n:
        raise ValueError(f"input index {j} is outside 0 to {n - 1}")
    if not 0 <= p <= 1:
        raise ValueError(f"p = {p} is not a probability")
    split = ptm.reshape(2**j, 2, 2**(n - 1 - j), 2**m)
    return ((1 - p) * split[:, 0] + p * split[:, 1]).reshape(-1, 2**m)
