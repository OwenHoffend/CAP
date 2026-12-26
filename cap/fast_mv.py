"""A faster way to build the input MV of an SNG model, for a dense A. Not in the paper.

The paper's method is `cap.copula`: list every RNS assignment kappa of (15), then evaluate the
copula at each entry of (19). That is O(T n 2^n), and T, the number of assignments with nonzero
weight, can reach (n*)^n. `mv_by_rns` gives the same MV without listing assignments.
"""
import numpy as np

from cap.copula import check_probabilities, check_sng_model, input_patterns


def mv_by_rns(s, A, P):
    """Input MV (19) of the SNG model (s, A), built by adding one RNS at a time.

    Entry q of the MV only involves the SNs in q = {j : q_j = 1}: the others are evaluated at 1,
    so they drop out of (14), and their weights in (16) sum to 1. An assignment splits q into
    disjoint sets S_1, ..., S_n*, where S_i holds the SNs that use RNS i, so (14) to (16) become

        p_q = sum over all such splits of g_1(S_1) g_2(S_2) ... g_n*(S_n*),
        g_i(S) = (product of A_ij over j in S) W(M(P_j : j in S, s_j = 1), M(P_j : j in S, s_j = -1)).

    Let p^(i) be this sum with only the first i RNSs. Then p^(0) is 1 for the empty set and 0
    otherwise, and p^(i)_q is the sum over all S inside q of g_i(S) p^(i-1)_(q without S). Each
    step takes at most 3^n multiplications, so the cost is O(n* 3^n) for any T.
    """
    s, A = check_sng_model(s, A)
    n = s.size
    P = check_probabilities(P, n)
    if P.ndim != 1:
        raise ValueError(f"P must be a vector, got shape {P.shape}")
    q = input_patterns(n)                                       # row S lists the SNs in the set S
    bound = np.maximum(np.where(q & (s > 0), P, 1).min(axis=1)
                       + np.where(q & (s < 0), P, 1).min(axis=1) - 1, 0)       # W(M, M), (14)
    p = np.zeros((2,) * n)                                      # axis j is q_j, X1 first
    p[(0,) * n] = 1
    for weights in A:
        g = np.where(q, weights, 1).prod(axis=1) * bound
        added = np.zeros_like(p)
        for S in np.flatnonzero(g):
            members = q[S].tolist()
            with_S = tuple(1 if member else slice(None) for member in members)
            without_S = tuple(0 if member else slice(None) for member in members)
            added[with_S] += g[S] * p[without_S]
        p = added
    return p.reshape(-1)
