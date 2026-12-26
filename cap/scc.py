"""Stochastic computing correlation (SCC), (3)."""
import numpy as np

BOUND_TOL = 1e-9       # rounding allowed before a probability is rejected as impossible
CONSTANT_TOL = 1e-12   # an SN this close to 0 or 1 is treated as constant


def scc(px, py, pxy):
    """SCC of two SNs from P_X, P_Y and the joint probability P_XY, (3).

    Returns NaN when P_X or P_Y is 0 or 1 (within 1e-12), where (3) is 0/0. Raises ValueError if
    a probability is outside [0, 1] or P_XY is outside the Fréchet-Hoeffding bounds, (10).
    """
    for name, p in (("P_X", px), ("P_Y", py)):
        if not -BOUND_TOL <= p <= 1 + BOUND_TOL:
            raise ValueError(f"{name} = {p} is not a probability")
    lower, upper = max(px + py - 1, 0), min(px, py)
    if not lower - BOUND_TOL <= pxy <= upper + BOUND_TOL:
        raise ValueError(f"P_XY = {pxy} is outside the Fréchet-Hoeffding bounds "
                         f"[{lower}, {upper}] for P_X = {px}, P_Y = {py}")
    if min(px, py) <= CONSTANT_TOL or max(px, py) >= 1 - CONSTANT_TOL:
        return float("nan")
    pxy = min(max(pxy, lower), upper)       # remove rounding outside the bounds
    independent = px * py
    if pxy > independent:
        return float((pxy - independent) / (upper - independent))
    return float((pxy - independent) / (independent - lower))


def scc_matrix(P, P_pair):
    """SCC matrix from the probabilities P and the matrix of pairwise joint probabilities.

    P_pair[i, j] is P(X_i = 1, X_j = 1), so its diagonal is P. The row, column and diagonal entry
    of a constant SN are NaN; see `scc`.
    """
    P, P_pair = np.asarray(P, dtype=float), np.asarray(P_pair, dtype=float)
    if P.ndim != 1 or P_pair.shape != (P.size, P.size):
        raise ValueError(f"P has shape {P.shape} but P_pair has shape {P_pair.shape}")
    return np.array([[scc(P[i], P[j], P_pair[i, j]) for j in range(P.size)] for i in range(P.size)])
