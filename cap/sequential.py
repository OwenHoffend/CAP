"""Sequential circuits as steady-state PTMs, Section III-C.

An FSM with s states has an s x s state-transition matrix T, where T[i, j] is the probability of
moving from state i to state j. T depends on the input DV v_in, so the steady state pi and the PTM
M_seq must be recomputed for every input point. The model assumes that the inputs are independent from
cycle to cycle.

M_seq is used like the PTM of a combinational circuit, for example as the first argument of
`cap.analyze`.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse.csgraph import connected_components

from cap.ptm import check_ptm, ptm_from_function

SUM_TOL = 1e-9


def steady_state(T):
    """Steady-state distribution of an FSM: pi = pi T with sum(pi) = 1.

    T: s x s state-transition matrix with rows that sum to 1. Raises ValueError if pi is not unique,
    which happens when the FSM can end up in separate sets of states that it never leaves.
    """
    T = np.array(T, dtype=float)
    if T.ndim != 2 or T.shape[0] != T.shape[1] or T.size == 0:
        raise ValueError(f"T must be a square matrix, got shape {T.shape}")
    if not (T >= 0).all() or not np.allclose(T.sum(axis=1), 1, rtol=0, atol=SUM_TOL):
        raise ValueError("each row of T must be nonnegative and sum to 1")
    count, label = connected_components(T > 0, connection="strong")
    closed = [c for c in range(count) if not T[np.ix_(label == c, label != c)].any()]
    if len(closed) > 1:
        raise ValueError(f"the steady state is not unique: the FSM has {len(closed)} separate sets of "
                         "states that it never leaves, so it depends on the initial state")
    recurrent = np.flatnonzero(label == closed[0])          # pi is 0 in all other states
    # Grassmann-Taksar-Heyman elimination: no subtractions, so small entries of pi stay accurate.
    Q = T[np.ix_(recurrent, recurrent)]
    for k in range(len(Q) - 1, 0, -1):
        Q[:k, k] /= Q[k, :k].sum()
        Q[:k, :k] += np.outer(Q[:k, k], Q[k, :k])
    weights = np.ones(1)
    for k in range(1, len(Q)):
        weights = np.append(weights, weights @ Q[:k, k])
    pi = np.zeros(len(T))
    pi[recurrent] = weights / weights.sum()
    return pi


def sequential_ptm(pi, ptms):
    """Steady-state PTM of a Mealy machine: M_seq = sum_i pi_i M_f,i, (33).

    pi: the steady-state distribution, for example from `steady_state`. ptms: one PTM per state, in
    the same order, all of the same shape.
    """
    pi = np.asarray(pi, dtype=float)
    if pi.ndim != 1 or not (pi >= 0).all() or not np.isclose(pi.sum(), 1, rtol=0, atol=SUM_TOL):
        raise ValueError("pi must be a nonnegative vector that sums to 1")
    ptms = [check_ptm(ptm)[0] for ptm in ptms]
    if len(ptms) != pi.size or len({ptm.shape for ptm in ptms}) != 1:
        raise ValueError(f"expected {pi.size} PTMs of equal shape, one per state, "
                         f"got shapes {[ptm.shape for ptm in ptms]}")
    return np.tensordot(pi, np.array(ptms), axes=1)


def synchronizer_ptm(depth, v_in):
    """Steady-state PTM of the depth-d synchronizer of Fig. 10, for the input DV v_in, (33).

    v_in: [v00, v01, v10, v11], where v01 is P(X = 0, Y = 1). Inputs and outputs both have X as the
    most significant bit. The PTM holds for this v_in only.
    """
    if depth != int(depth) or depth < 1:
        raise ValueError(f"depth must be a positive integer, got {depth}")
    v_in = np.asarray(v_in, dtype=float)
    if v_in.shape != (4,):
        raise ValueError(f"v_in must have 4 entries, got shape {v_in.shape}")
    if not (v_in >= -SUM_TOL).all() or not np.isclose(v_in.sum(), 1, rtol=0, atol=SUM_TOL):
        raise ValueError(f"v_in = {v_in} is not a distribution vector")
    _, v01, v10, _ = np.maximum(v_in, 0)                    # removes rounding below 0
    return sequential_ptm(_synchronizer_steady_state(int(depth), v01, v10),
                          _synchronizer_state_ptms(int(depth)))


def _synchronizer_steady_state(depth, v01, v10):
    """The s = 2d + 1 state probabilities, pi_i proportional to (v01/v10)^(i-1).

    v01 and v10 are nonnegative. State 1 is the left end of Fig. 10: v10 moves the state left and v01
    moves it right. If both are 0 the state never moves, and any distribution gives the same outputs.
    """
    s = 2 * depth + 1
    if v01 == v10 == 0:
        #the state never moves, so it stays at the initial (middle) state
        return np.eye(s)[depth] #unit vector with a single 1 in the center
    vmax = max(v01, v10) #scale v01 and v10 by the maximum of the two, for numerical stability
    v01 = v01 / vmax
    v10 = v10 / vmax
    denom = sum(v01**(j-1) * v10**(s-j) for j in range(1, s+1))
    return np.array([v01**(i-1) * v10**(s-i) / denom for i in range(1, s+1)], dtype=float)


def _synchronizer_step(held, depth, x, y):
    """Outputs of the synchronizer. held: number of 1s held back from Y, or from X if negative."""
    if x == y or held == (-depth if x else depth):          # nothing to pair, or no room to hold a 1
        return x, y
    release = held > 0 if x else held < 0                   # pair this 1 with one held from the other SN
    return (1, 1) if release else (0, 0)


@lru_cache
def _synchronizer_state_ptms(depth):
    """M_f,i for states 1 to 2d + 1. They do not depend on v_in."""
    return [ptm_from_function(lambda x, y, held=held: _synchronizer_step(held, depth, x, y), 2)
            for held in range(-depth, depth + 1)]
