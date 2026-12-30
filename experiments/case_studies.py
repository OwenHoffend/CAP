"""Simulation and CAP side of the case studies, as used by Table IV and Fig. 9.

Both sides are vectorized over the samples, and both return the output probability and the SCC at the
correlation-sensitive gate, one of each per sample. The SCC is NaN where a signal is constant. The simulated
runtime includes the LFSRs and the SNGs. The CAP runtime is that of `cap.circuits`, which runs the general
procedure with the groups of Section IV-A. The setup, including the group PTMs, is done once per circuit, on
first use.
"""
import numpy as np

import cap
from cap import circuits, sequential
from experiments import sim

W_BITS = 6          # default precision of the SNGs, as in sc_sim2


def simulate_sobel(X, N, rng, w=W_BITS):
    """P_F and SCC(W1, W2) of the Sobel circuit. All X inputs share one RNS."""
    def circuit(*bits):
        w1, w2, f = circuits.sobel_signals(*bits)
        return f, w1, w2, w1 & w2

    P = np.delete(X, 4, axis=1)                                     # the circuit does not use X5
    P_F, *P_W = sim.simulate(circuit, P, [0] * 8, N, w, 3, rng).T
    return P_F, cap.scc(*P_W)


def simulate_mac_relu(X, W, N, rng, w=W_BITS):
    """P_F and SCC(Z, R) of the MAC-ReLU circuit. The W inputs share one RNS; X and R share another."""
    k = X.shape[1]
    P = np.hstack([W, X, np.full((len(X), 1), circuits.P_R)])
    rns = [0] * k + [1] * (k + 1)
    P_Z, P_R, P_F = sim.simulate(circuits.mac_relu_circuit, P, rns, N, w, k.bit_length() - 1, rng).T
    return P_F, cap.scc(P_Z, P_R, P_Z + P_R - P_F)                  # F = Z OR R, so this is P(Z = R = 1)


def prepare_synchronizer(depth):
    """CAP for the depth-d synchronizer with uncorrelated inputs, for many samples at once.

    Returns a function that takes P_X and P_Y, one row per sample, and returns (P(X' = Y' = 1), output SCC).
    That probability is the output of an AND gate after the synchronizer, which should be min(P_X, P_Y).
    M_seq depends on the sample, so this evaluates (33) and (26) with one M_seq per row. It gives the same
    result as `cap.analyze` with `synchronizer_ptm`, which take one sample at a time.
    """
    copula = cap.FHCopula(np.ones(2), np.eye(2))
    state_ptms = np.array(sequential._synchronizer_state_ptms.__wrapped__(depth))      # not from its cache
    power = np.arange(2 * depth + 1)

    def analyze(P):
        v_in = np.maximum(cap.mv_to_dv(cap.mv_from_copula(copula, P)), 0)
        v01, v10 = v_in[:, 1:2], v_in[:, 2:3]
        largest = np.maximum(v01, v10)
        still = largest == 0                        # the state never moves, so every pi gives the same outputs
        scale = np.where(still, 1, largest)
        pi = np.where(still, 1, (v01 / scale)**power * (v10 / scale)**power[::-1])
        pi /= pi.sum(axis=1, keepdims=True)
        M_seq = np.tensordot(pi, state_ptms, axes=1)
        p_out = cap.dv_to_mv((v_in[:, None] @ M_seq)[:, 0])
        return p_out[:, 3], cap.scc(p_out[:, 2], p_out[:, 1], p_out[:, 3])

    return analyze


def simulate_synchronizer(P, depth, N, rng):
    """P(X' = Y' = 1) and the output SCC of the synchronizer with uncorrelated inputs.

    The RNSs are ideal, as in Fig. 11. Successive states of an LFSR are correlated, which changes the output
    of a sequential circuit for any N, while CAP assumes that the inputs are independent from cycle to cycle.
    """
    X, Y = (rng.random((2, len(P), N)) < P.T[..., None]).view(np.uint8)
    X, Y = sim.synchronizer(X, Y, depth)
    P_XY = (X & Y).mean(axis=1)
    return P_XY, cap.scc(X.mean(axis=1), Y.mean(axis=1), P_XY)
