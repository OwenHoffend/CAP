"""The combinational case studies, Section III-A and III-B, with the partitions of Section IV-A.

Each circuit is analyzed for many input samples at once, one row per sample. All values are
unipolar probabilities. MUX select inputs have probability 0.5 and are uncorrelated with each other
and with all other inputs, so a MUX averages its two data inputs.

The copula is evaluated on primary inputs only. Joint probabilities of internal signals are
computed from it through the circuit, as Section IV-A requires.
"""
import numpy as np

from cap.copula import FHCopula, check_probabilities
from cap.scc import scc

P_R = 0.5       # the constant ReLU input R, which is 0 in bipolar encoding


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
    """Sobel edge detector of Fig. 7(a), from six two-input copulas, (31) and (34).

    X: one 3 x 3 window per row, as P_X1 to P_X9 in row order. All X inputs share one RNS, so
    SCC(X_i, X_j) = 1. The circuit does not use the center pixel X5.

    Returns (P_F, SCC(W1, W2)), one of each per window. The SCC is NaN where W1 or W2 is constant.
    """
    x1, x2, x3, x4, _, x6, x7, x8, x9 = _samples(X, "X", 9).T
    copula = FHCopula([1, 1], [[1, 1]])

    def joint(a, b):
        return copula(np.stack([a, b], axis=-1))

    w1, w2 = _kernel_sum(x1, x2, x3), _kernel_sum(x7, x8, x9)
    w3, w4 = _kernel_sum(x1, x4, x7), _kernel_sum(x3, x6, x9)
    w12 = _kernel_sum(joint(x1, x7), joint(x2, x8), joint(x3, x9))                      # (34)
    w34 = _kernel_sum(joint(x1, x3), joint(x4, x6), joint(x7, x9))
    P_F = (w1 + w2 - 2 * w12 + w3 + w4 - 2 * w34) / 2                                   # (31)
    return P_F, scc(w1, w2, w12)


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
    copula = FHCopula([1, 1, 1], [[1, 0, 0], [0, 1, 1]])        # SNs W_i, X_i, R

    def joint(w, x, r):
        return copula(np.stack(np.broadcast_arrays(w, x, r), axis=-1))

    # The XNOR output V_i is 1 - W_i - X_i + 2 W_i X_i, and Z averages the V_i.
    P_Z = np.mean(1 - W - X + 2 * joint(W, X, 1), axis=1)
    P_ZR = np.mean(P_R - joint(W, 1, P_R) - joint(1, X, P_R) + 2 * joint(W, X, P_R), axis=1)
    return P_Z + P_R - P_ZR, scc(P_Z, P_R, P_ZR)


def mac_relu_target(X, W):
    """The intended MAC-ReLU function, (32), as the unipolar probability max(P_Z, 0.5)."""
    X, W = _mac_inputs(X, W)
    return np.maximum(np.mean(1 - W - X + 2 * W * X, axis=1), P_R)
