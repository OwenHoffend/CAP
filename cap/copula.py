"""The FH copula model, Section II-C, and the input MV, Section II-D."""
from itertools import product

import numpy as np

SUM_TOL = 1e-9


def check_sng_model(s, A):
    """Return (s, A) as new float arrays, or raise ValueError if they are not an SNG model."""
    s, A = np.array(s, dtype=float), np.array(A, dtype=float)
    if s.ndim != 1 or s.size == 0 or not np.isin(s, (-1, 1)).all():
        raise ValueError("s must be a nonempty vector of 1 and -1")
    if A.ndim != 2 or A.shape[1] != s.size:
        raise ValueError(f"A must be n* x n with one column per SN (n = {s.size}), "
                         f"got shape {A.shape}")
    if not (A >= 0).all():
        raise ValueError("A has a negative or NaN entry")
    if not np.allclose(A.sum(axis=0), 1, rtol=0, atol=SUM_TOL):
        raise ValueError(f"the columns of A must sum to 1, got {A.sum(axis=0)} "
                         "(rows are RNSs, columns are SNs)")
    return s, A


def check_probabilities(P, n):
    """Return P as a float array of shape (..., n), or raise ValueError."""
    P = np.asarray(P, dtype=float)
    if P.ndim == 0 or P.shape[-1] != n:
        raise ValueError(f"expected {n} probabilities, got shape {P.shape}")
    if not ((P >= 0) & (P <= 1)).all():
        raise ValueError("P has an entry outside [0, 1]")
    return P


def input_patterns(n):
    """All 2^n patterns q as a boolean matrix, in counting order. Column 0 is X1."""
    return ((np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(bool)


class FHCopula:
    """Copula of the SNG model (s, A), (14) to (16).

    s: n signs, each 1 or -1. A: n* x n magnitude matrix (row = RNS, column = SN) with columns
    that sum to 1.

    `terms` lists the integer copulas of (15) as (weight, groups). Each group holds the SNs that
    share one RNS, as (indices with s_j = 1, indices with s_j = -1). Assignments with zero weight
    are skipped, and assignments that group the SNs in the same way are merged.

    Building the copula visits every assignment with nonzero weight, up to (n*)^n of them. For a
    dense A with about 8 SNs or more, use `cap.mv_by_rns` to get the input MV instead.
    """

    def __init__(self, s, A):
        self.s, self.A = check_sng_model(s, A)
        self.n = self.s.size
        self.terms = self._build_terms()

    def _build_terms(self):
        """Weights (16), merged over equal groupings of the SNs."""
        weights = {}
        for kappa in product(*(np.flatnonzero(column).tolist() for column in self.A.T)):
            labels = {}                     # number the RNSs by first use, so equal groupings match
            grouping = tuple(labels.setdefault(k, len(labels)) for k in kappa)
            weight = float(np.prod(self.A[kappa, range(self.n)]))
            weights[grouping] = weights.get(grouping, 0.0) + weight
        terms = []
        for grouping, weight in weights.items():
            label = np.array(grouping)
            groups = [(np.flatnonzero((label == i) & (self.s > 0)),
                       np.flatnonzero((label == i) & (self.s < 0))) for i in range(label.max() + 1)]
            terms.append((weight, groups))
        return terms

    def __call__(self, P):
        """Evaluate (15) at P, one probability per SN.

        P may also have shape (..., n), which evaluates the copula at each point.
        """
        P = check_probabilities(P, self.n)
        total = np.zeros(P.shape[:-1])
        for weight, groups in self.terms:
            value = np.full(P.shape[:-1], weight)
            for positive, negative in groups:       # W(M(positive), M(negative)), (14)
                value = value * np.maximum(P[..., positive].min(axis=-1, initial=1)
                                           + P[..., negative].min(axis=-1, initial=1) - 1, 0)
            total = total + value
        return float(total) if total.ndim == 0 else total


def mv_from_copula(copula, P):
    """Input MV, (19): entry q is the copula at P_j where q_j = 1 and at 1 where q_j = 0.

    copula: a callable that takes an array of shape (..., n) and returns one value per point.
    P: n probabilities, or an array of shape (..., n), which gives one MV per point.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim == 0 or P.size == 0:
        raise ValueError(f"P must be a nonempty vector, or one vector per row, got shape {P.shape}")
    return copula(np.where(input_patterns(P.shape[-1]), P[..., None, :], 1.0))
