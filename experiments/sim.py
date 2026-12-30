"""Bit-level simulation of stochastic circuits, vectorized over samples and clock cycles.

Bitstreams are uint8 arrays of 0 and 1 whose last axis is time, so the gate-level functions in
`cap.circuits` run on them unchanged.
"""
import numpy as np

import cap

# Feedback taps of maximal-length LFSRs, by register width. tests/test_simulator.py checks the periods.
TAPS = {8: (8, 6, 5, 4), 9: (9, 5), 10: (10, 7), 11: (11, 9), 12: (12, 6, 4, 1), 13: (13, 4, 3, 1),
        14: (14, 5, 3, 1), 15: (15, 14), 16: (16, 15, 13, 4), 17: (17, 14), 18: (18, 11),
        19: (19, 6, 2, 1), 20: (20, 17), 21: (21, 19), 22: (22, 21), 23: (23, 18)}
CHUNK = 2**18       # bits of each SN simulated at once, so that the arrays stay in the cache


def lfsr_step(state, width):
    """The next state of an LFSR, for an array of states.

    The feedback is inverted when all bits but the last are 0. This adds the all-zero state, so the
    period is 2^width.
    """
    feedback = (state & (2**(width - 1) - 1)) == 0
    for tap in TAPS[width]:
        feedback = feedback ^ (state >> (tap - 1)) & 1
    return (state << 1 | feedback) & (2**width - 1)


def lfsr_states(width, samples, N, rng):
    """N successive LFSR states, one row per sample, each from a random initial state."""
    if width not in TAPS:
        raise ValueError(f"no feedback taps for an LFSR of width {width}")
    states = np.empty((N, samples), dtype=np.uint32)
    state = rng.integers(2**width, size=samples, dtype=np.uint32)
    for t in range(N):
        states[t] = state
        state = lfsr_step(state, width)
    return states.T


def simulate(circuit, P, rns, N, w, selects, rng):
    """P_Z of a combinational circuit, measured on bitstreams of length N from LFSR-based SNGs.

    circuit: takes one bitstream array per input, then the select inputs. P: one row per sample and
    one column per input. rns: the number of the RNS that generates each input, counting from 0.
    selects: number of select inputs, with probability 0.5.

    Every sample has one LFSR. Each RNS is a separate group of w of its bits, and each select input
    is one more bit. A comparator SNG outputs 1 when its RNS is less than P, truncated to w bits.

    Returns one row per sample and one column per output.
    """
    P, rns = np.asarray(P, dtype=float), np.asarray(rns)
    threshold = np.floor(P * 2**w).astype(np.uint32)
    states = lfsr_states(w * (rns.max() + 1) + selects, len(P), N, rng)
    size, rows = max(CHUNK // N, 1), []
    for i in range(0, len(P), size):
        chunk = states[i:i + size]
        R = [chunk >> (selects + w * k) & (2**w - 1) for k in range(rns.max() + 1)]
        X = [(R[k] < threshold[i:i + size, j, None]).view(np.uint8) for j, k in enumerate(rns)]
        S = [(chunk >> j & 1).astype(np.uint8) for j in range(selects)]
        Z = circuit(*X, *S)
        rows.append([z.mean(axis=-1) for z in (Z if isinstance(Z, tuple) else (Z,))])
    return np.concatenate(rows, axis=1).T


def sng_model_bitstreams(s, A, P, N, rng):
    """Bitstreams from the MUX-based SNG (s, A) of Section II-B, with ideal random RNSs.

    P has shape (..., n). Returns shape (n, ..., N). In every cycle, SN j selects RNS k with
    probability A[k, j], independently of the other SNs, and complements it if s_j = -1.
    """
    s, A, P = np.asarray(s), np.asarray(A), np.asarray(P, dtype=float)
    shape = (*P.shape[:-1], N)
    R = rng.random((len(A), *shape))
    X = np.empty((len(s), *shape), dtype=np.uint8)
    for j in range(len(s)):
        k = rng.choice(len(A), size=shape, p=A[:, j])
        r = np.take_along_axis(R, k[None], axis=0)[0]
        X[j] = (r if s[j] > 0 else 1 - r) < P[..., j, None]
    return X


def synchronizer(X, Y, depth):
    """The depth-d synchronizer of Fig. 10, clock by clock. It starts with no 1s held back."""
    held = np.zeros(X.shape[:-1], dtype=int)        # 1s held back from Y, or from X if negative
    ZX, ZY = X.copy(), Y.copy()
    for t in range(X.shape[-1]):
        move = Y[..., t].astype(int) - X[..., t]    # 1 if only Y is 1, -1 if only X is 1
        pair = held * move < 0                      # release a 1 held back from the other SN
        hold = (move != 0) & ~pair & (held * move < depth)
        ZX[..., t] = np.where(pair, 1, np.where(hold, 0, X[..., t]))
        ZY[..., t] = np.where(pair, 1, np.where(hold, 0, Y[..., t]))
        held = np.clip(held + move, -depth, depth)
    return ZX, ZY


def measured_scc(X, Y):
    """SCC of bitstreams, (3), with the probabilities measured over the last axis."""
    return cap.scc(X.mean(axis=-1), Y.mean(axis=-1), (X & Y).mean(axis=-1))
