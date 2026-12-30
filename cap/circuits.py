"""The combinational case studies, Section III-A and III-B, with the partitions of Section IV-A.

Each circuit is analyzed for many input samples at once, one row per sample. All values are
unipolar probabilities. The circuits are written gate by gate and analyzed
with `cap.PreparedCircuit`, so the work that
does not depend on the samples is done once per circuit. MUX select inputs have probability 0.5 and are uncorrelated with each other and with all
other inputs.
"""
from functools import lru_cache

import numpy as np

from cap.analysis import PreparedCircuit
from cap.copula import check_probabilities
from cap.partition import group_ptms

P_R = 0.5       # the constant ReLU input R, which is 0 in bipolar encoding


def _mux(a, b, s):
    """MUX gate: a if s = 0, b if s = 1."""
    return (a & (1 ^ s)) | (b & s)


def sobel_layer_1_top(x1, x2, x3, x7, x8, x9, s1, s2):
    """W1 and W2 of Fig. 7(a). Layer 1 bottom is the same circuit with other pixels."""
    return _mux(_mux(x1, x3, s1), x2, s2), _mux(_mux(x7, x9, s1), x8, s2)


def sobel_signals(x1, x2, x3, x4, x6, x7, x8, x9, s1, s2, s3):
    """W1, W2 and F of Fig. 7(a). The circuit does not use the center pixel X5."""
    w1, w2 = sobel_layer_1_top(x1, x2, x3, x7, x8, x9, s1, s2)
    w3, w4 = sobel_layer_1_top(x1, x4, x7, x3, x6, x9, s1, s2)
    return w1, w2, _mux(w1 ^ w2, w3 ^ w4, s3)


def sobel_circuit(*bits):
    """F of Fig. 7(a), from the inputs of `sobel_signals`."""
    return sobel_signals(*bits)[2]


# Section IV-A, Example 1, as input numbers of the two circuits above.
SOBEL_GROUPS = ((0, 5), (1, 6), (2, 7), (0, 2), (3, 4), (5, 7))     # X1X7 X2X8 X3X9 X1X3 X4X6 X7X9
SOBEL_TOP_GROUPS = ((0, 3), (1, 4), (2, 5))                         # X1X7 X2X8 X3X9


def prepare_sobel():
    """The prepared analyses of F and of layer 1 top. All X inputs share one RNS."""
    full = group_ptms(sobel_circuit, 8, SOBEL_GROUPS, selects=3)
    top = group_ptms(sobel_layer_1_top, 6, SOBEL_TOP_GROUPS, selects=2)
    return (PreparedCircuit(full, model=(np.ones(8), np.ones((1, 8))), groups=SOBEL_GROUPS),
            PreparedCircuit(top, model=(np.ones(6), np.ones((1, 6))), groups=SOBEL_TOP_GROUPS))


_prepared_sobel = lru_cache(prepare_sobel)      # built on first use


def mac_relu_circuit(*bits):
    """Z, R and F of Fig. 8. bits: W_1 to W_k, X_1 to X_k, R, then log2(k) selects."""
    k = next(k for k in (2**i for i in range(len(bits))) if 2 * k + 1 + k.bit_length() - 1 == len(bits))
    w, x, r, selects = bits[:k], bits[k:2*k], bits[2*k], bits[2*k + 1:]
    z = [1 ^ a ^ b for a, b in zip(w, x, strict=True)]              # XNOR gates
    for s in selects:                                               # one level of the MUX tree
        z = [_mux(a, b, s) for a, b in zip(z[0::2], z[1::2], strict=True)]
    return z[0], r, z[0] | r


def mac_relu_groups(k):
    """The groups {W_i, X_i, R} of Section IV-A, Example 2, as input numbers of the circuit above."""
    return [(i, k + i, 2 * k) for i in range(k)]


def prepare_mac_relu(k):
    """The prepared analysis for k input pairs. One RNS is for the W inputs, one for X and R."""
    groups = mac_relu_groups(k)
    A = np.zeros((2, 2 * k + 1))
    A[0, :k] = A[1, k:] = 1
    ptms = group_ptms(mac_relu_circuit, 2 * k + 1, groups, selects=k.bit_length() - 1)
    return PreparedCircuit(ptms, model=(np.ones(2 * k + 1), A), groups=groups)


_prepared_mac_relu = lru_cache(prepare_mac_relu)        # built on first use, for each k


def _samples(X, name, n=None):
    """Return X as a float matrix with one row per sample, or raise ValueError."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.size == 0:
        raise ValueError(f"{name} must be a nonempty matrix with one row per sample, "
                         f"got shape {X.shape}")
    return check_probabilities(X, X.shape[1] if n is None else n)


def _kernel_sum(a, b, c):
    """The two-MUX scaled adder of Fig. 7(a): (a + 2b + c) / 4."""
    return (a + 2 * b + c) / 4


def sobel(X):
    """Sobel edge detector of Fig. 7(a), from the six two-input groups of Section IV-A, Example 1.

    The SCC comes from a separate analysis of layer 1 top: W1 and W2 cannot be extra outputs of the
    first analysis, because the output MV would then hold P(W1 = W2 = F = 1), which the groups do not
    determine.

    X: one 3 x 3 window per row, as P_X1 to P_X9 in row order. All X inputs share one RNS, so
    SCC(X_i, X_j) = 1. The circuit does not use the center pixel X5.

    Returns (P_F, SCC(W1, W2)), one of each per window. The SCC is NaN where W1 or W2 is constant.
    """
    X = _samples(X, "X", 9)
    full, top = _prepared_sobel()
    return full(X[:, [0, 1, 2, 3, 5, 6, 7, 8]]).P_out[:, 0], top(X[:, [0, 1, 2, 6, 7, 8]]).C_out[:, 0, 1]


def sobel_target(X):
    """The intended Sobel function, (30), for windows X as in `sobel`."""
    x1, x2, x3, x4, _, x6, x7, x8, x9 = _samples(X, "X", 9).T
    return (np.abs(_kernel_sum(x1, x2, x3) - _kernel_sum(x7, x8, x9))
            + np.abs(_kernel_sum(x1, x4, x7) - _kernel_sum(x3, x6, x9))) / 2


def _mac_inputs(X, W):
    """Check the inputs of the MAC-ReLU circuit and return them as float matrices."""
    X, W = _samples(X, "X"), _samples(W, "W")
    if X.shape != W.shape:
        raise ValueError(f"X has shape {X.shape} but W has shape {W.shape}")
    k = X.shape[1]
    if k & (k - 1):
        raise ValueError(f"k = {k} is not a power of 2, so MUXes with P_S = 0.5 cannot weight the "
                         "products equally")
    return X, W


def mac_relu(X, W):
    """MAC-ReLU layer of Fig. 8, from the k groups {W_i, X_i, R} of Section IV-A, Example 2.

    X, W: one row per sample and one column per input pair, with k a power of 2. The W inputs
    share one RNS. The X inputs share another one with R, so SCC(R, X_i) = 1 and
    SCC(R, W_i) = SCC(W_i, X_j) = 0.

    Returns (P_F, SCC(Z, R)), one of each per sample, where Z is the MUX output that enters the OR
    gate. The SCC is NaN where Z is constant.
    """
    X, W = _mac_inputs(X, W)
    samples, k = X.shape
    P = np.hstack([W, X, np.full((samples, 1), P_R)])
    r = _prepared_mac_relu(k)(P)
    return r.P_out[:, 2], r.C_out[:, 0, 1]                          # outputs Z, R, F


def mac_relu_target(X, W):
    """The intended MAC-ReLU function, (32), as the unipolar probability max(P_Z, 0.5)."""
    X, W = _mac_inputs(X, W)
    return np.maximum(np.mean(1 - W - X + 2 * W * X, axis=1), P_R)
