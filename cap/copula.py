"""The FH copula model, Section II-C, and the input MV, Section II-D."""
from itertools import product

import numpy as np

SUM_TOL = 1e-9


class FHCopula:
    """Copula of the SNG model (s, A), (14) to (16).

    s: n signs, each 1 or -1. A: n* x n magnitude matrix (row = RNS, column = SN) with columns
    that sum to 1.

    `terms` lists the integer copulas of (15) as (weight, groups). Each group holds the SNs that
    share one RNS, as (indices with s_j = 1, indices with s_j = -1). Assignments with zero weight
    are skipped, and assignments that group the SNs in the same way are merged.
    """

    def __init__(self, s, A):
        self.s, self.A = np.array(s, dtype=float), np.array(A, dtype=float)
        if self.s.ndim != 1 or self.s.size == 0 or not np.isin(self.s, (-1, 1)).all():
            raise ValueError("s must be a nonempty vector of 1 and -1")
        if self.A.ndim != 2 or self.A.shape[1] != self.s.size:
            raise ValueError(f"A must be n* x n with one column per SN (n = {self.s.size}), "
                             f"got shape {self.A.shape}")
        if not (self.A >= 0).all():
            raise ValueError("A has a negative or NaN entry")
        if not np.allclose(self.A.sum(axis=0), 1, rtol=0, atol=SUM_TOL):
            raise ValueError(f"the columns of A must sum to 1, got {self.A.sum(axis=0)} "
                             "(rows are RNSs, columns are SNs)")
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
        P = np.asarray(P, dtype=float)
        if P.ndim == 0 or P.shape[-1] != self.n:
            raise ValueError(f"expected {self.n} probabilities, got shape {P.shape}")
        if not ((P >= 0) & (P <= 1)).all():
            raise ValueError("P has an entry outside [0, 1]")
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

    copula: a callable that takes an array of shape (2^n, n) and returns 2^n values.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 1 or P.size == 0:
        raise ValueError(f"P must be a nonempty vector, got shape {P.shape}")
    n = P.size
    q = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1      # column 0 is X1
    return copula(np.where(q == 1, P, 1.0))
