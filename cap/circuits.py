"""The combinational case studies, Section III-A and III-B, with the partitions of Section IV-A.

Each circuit is analyzed for many input samples at once, one row per sample. All values are
unipolar probabilities.

Each group of primary inputs gets its own copula (15), input MV (19) and DV (23). Every gate after that
is a PTM applied to a DV, (26). MUX select inputs have probability 0.5 and are uncorrelated with each
other and with all other inputs, so they are averaged out of the MUX PTMs.

A MUX PTM needs the joint DV of its two data inputs, which come from different groups. The output does
not depend on their joint probability (CI, Definition 1), so any joint DV with the right group DVs gives
the same output. The code uses the one where the groups are independent. It is not the joint DV of the
real circuit, where groups can share an RNS. The copula is evaluated on primary inputs only.
"""
import numpy as np

from cap.copula import FHCopula, check_probabilities, mv_from_copula
from cap.ptm import average_out_input, ptm_from_function
from cap.scc import scc
from cap.vectors import dv_to_mv, mv_to_dv

P_R = 0.5       # the constant ReLU input R, which is 0 in bipolar encoding


def _mux(a, b, s):
    """MUX gate: a if s = 0, b if s = 1."""
    return (a & (1 ^ s)) | (b & s)


# Sobel, Fig. 7(a). Each group holds two pixels that share an RNS.
SOBEL_COPULA = FHCopula([1, 1], [[1, 1]])
XOR_PTM = ptm_from_function(lambda a, b: a ^ b, 2)
MUX_PTM = average_out_input(ptm_from_function(_mux, 3), 2, 0.5)
# The two MUXes in the same position of the W1 and W2 trees (or W3 and W4), which share a select.
# Inputs: a1, a2 from one group and b1, b2 from another.
MUX_PAIR_PTM = average_out_input(
    ptm_from_function(lambda a1, a2, b1, b2, s: (_mux(a1, b1, s), _mux(a2, b2, s)), 5), 4, 0.5)

# MAC-ReLU, Fig. 8. Each group holds W_i, X_i, R. R shares the RNS of the X inputs.
MAC_COPULA = FHCopula([1, 1, 1], [[1, 0, 0], [0, 1, 1]])
XNOR_PTM = ptm_from_function(lambda w, x, r: (1 ^ w ^ x, r), 3)
MUX_R_PTM = average_out_input(ptm_from_function(lambda a, b, r, s: (_mux(a, b, s), r), 4), 3, 0.5)
OR_PTM = ptm_from_function(lambda z, r: z | r, 2)


def _input_dv(copula, P):
    """Input DV of one group, Q_n^-1 p_in, (19) and (23). The last axis of P is the inputs."""
    return mv_to_dv(mv_from_copula(copula, P))


def _independent(v_a, v_b):
    """Joint DV of two disjoint groups of signals, taken as independent. Use only before a CI gate."""
    return (v_a[..., :, None] * v_b[..., None, :]).reshape(*v_a.shape[:-1], -1)


def _independent_given_r(v_a, v_b):
    """Joint DV of (A, B, R) from the DVs of (A, R) and (B, R): both groups contain R, so A and B are
    taken as independent for each value of R. Use only before a gate that is CI for A and B."""
    v_a, v_b = (v.reshape(*v.shape[:-1], 2, 2) for v in (v_a, v_b))
    joint = v_a[..., :, None, :] * v_b[..., None, :, :] / np.array([1 - P_R, P_R])
    return joint.reshape(*joint.shape[:-3], 8)


def _pair_scc(v):
    """SCC of the two signals with DV v."""
    _, p2, p1, p12 = np.moveaxis(dv_to_mv(v), -1, 0)
    return scc(p1, p2, p12)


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

    X: one 3 x 3 window per row, as P_X1 to P_X9 in row order. All X inputs share one RNS, so
    SCC(X_i, X_j) = 1. The circuit does not use the center pixel X5.

    Returns (P_F, SCC(W1, W2)), one of each per window. The SCC is NaN where W1 or W2 is constant.
    """
    X = _samples(X, "X", 9)

    def pixels(a, b):
        return _input_dv(SOBEL_COPULA, X[:, [a - 1, b - 1]])

    def layer_1(corner_1, middle, corner_2):
        """DV of (W1, W2) or (W3, W4) from its three groups. The middle group has weight 1/2."""
        corners = _independent(pixels(*corner_1), pixels(*corner_2)) @ MUX_PAIR_PTM
        return _independent(corners, pixels(*middle)) @ MUX_PAIR_PTM

    v_top = layer_1((1, 7), (2, 8), (3, 9))                         # (W1, W2)
    v_bottom = layer_1((1, 3), (4, 6), (7, 9))                      # (W3, W4)
    v_F = _independent(v_top @ XOR_PTM, v_bottom @ XOR_PTM) @ MUX_PTM
    return dv_to_mv(v_F)[:, 1], _pair_scc(v_top)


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
    groups = np.stack([W, X, np.full_like(X, P_R)], axis=-1)        # sample, group, (W_i, X_i, R)
    v = _input_dv(MAC_COPULA, groups) @ XNOR_PTM                    # DV of (XNOR output, R) per group
    while v.shape[1] > 1:                                           # one level of the MUX tree
        v = _independent_given_r(v[:, 0::2], v[:, 1::2]) @ MUX_R_PTM
    v = v[:, 0]                                                     # DV of (Z, R)
    return dv_to_mv(v @ OR_PTM)[:, 1], _pair_scc(v)


def mac_relu_target(X, W):
    """The intended MAC-ReLU function, (32), as the unipolar probability max(P_Z, 0.5)."""
    X, W = _mac_inputs(X, W)
    return np.maximum(np.mean(1 - W - X + 2 * W * X, axis=1), P_R)
