"""Stochastic computing correlation (SCC), (3)."""
import numpy as np

BOUND_TOL = 1e-9       # rounding allowed before a probability is rejected as impossible
CONSTANT_TOL = 1e-12   # an SN this close to 0 or 1 is treated as constant


def scc(px, py, pxy):
    """SCC of two SNs from P_X, P_Y and the joint probability P_XY, (3).

    Returns NaN when P_X or P_Y is 0 or 1 (within 1e-12), where (3) is 0/0. Raises ValueError if
    a probability is outside [0, 1] or P_XY is outside the Fréchet-Hoeffding bounds, (10).

    The arguments may also be arrays, which are broadcast together to give one SCC per entry.
    """
    px, py, pxy = np.broadcast_arrays(*(np.asarray(p, dtype=float) for p in (px, py, pxy)))
    for name, p in (("P_X", px), ("P_Y", py)):
        bad = ~((p >= -BOUND_TOL) & (p <= 1 + BOUND_TOL))               # also catches NaN
        if bad.any():
            raise ValueError(f"{name} = {p[bad][0]} is not a probability")
    lower, upper = np.maximum(px + py - 1, 0), np.minimum(px, py)
    bad = ~((pxy >= lower - BOUND_TOL) & (pxy <= upper + BOUND_TOL))
    if bad.any():
        raise ValueError(f"P_XY = {pxy[bad][0]} is outside the Fréchet-Hoeffding bounds "
                         f"[{lower[bad][0]}, {upper[bad][0]}] for P_X = {px[bad][0]}, "
                         f"P_Y = {py[bad][0]}")
    constant = (upper <= CONSTANT_TOL) | (np.maximum(px, py) >= 1 - CONSTANT_TOL)
    independent = px * py
    difference = np.clip(pxy, lower, upper) - independent   # clip removes rounding outside the bounds
    bound = np.where(difference > 0, upper - independent, independent - lower)
    result = np.where(constant, np.nan, difference / np.where(constant, 1, bound))
    return float(result) if result.ndim == 0 else result


def scc_matrix(P, P_pair):
    """SCC matrix from the probabilities P and the matrix of pairwise joint probabilities.

    P_pair[i, j] is P(X_i = 1, X_j = 1), so its diagonal is P. The row, column and diagonal entry
    of a constant SN are NaN; see `scc`. Both may have the same extra leading axes, which gives one
    matrix per point.
    """
    P, P_pair = np.asarray(P, dtype=float), np.asarray(P_pair, dtype=float)
    if P.ndim == 0 or P_pair.shape != (*P.shape, P.shape[-1]):
        raise ValueError(f"P has shape {P.shape} but P_pair has shape {P_pair.shape}")
    return scc(P[..., :, None], P[..., None, :], P_pair)
