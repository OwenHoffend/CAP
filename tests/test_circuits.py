"""The partitioned case studies must equal a full analysis of the whole circuit."""
import numpy as np
import pytest

import cap
from cap import circuits


def sobel_with_layer_1(x1, x2, x3, x4, x6, x7, x8, x9, s1, s2, s3):
    top = circuits.sobel_layer_1_top(x1, x2, x3, x7, x8, x9, s1, s2)
    return *top, circuits.sobel_circuit(x1, x2, x3, x4, x6, x7, x8, x9, s1, s2, s3)


def without_selects(ptm, count):
    """Average out the last `count` inputs."""
    for _ in range(count):
        ptm = cap.average_out_input(ptm, cap.vectors.num_bits(len(ptm)) - 1, .5)
    return ptm


def one_rns_per_group(*sizes):
    """A for groups of SNs that share an RNS within the group only."""
    return np.repeat(np.eye(len(sizes)), sizes, axis=1)


def test_sobel_equals_the_unpartitioned_circuit():
    ptm, A = cap.ptm_from_function(sobel_with_layer_1, 11), one_rns_per_group(8, 1, 1, 1)
    X = np.random.default_rng(0).random((8, 9))
    P_F, scc = circuits.sobel(X)
    for x, p, c in zip(X, P_F, scc, strict=True):
        full = cap.analyze(ptm, [*np.delete(x, 4), .5, .5, .5], model=(np.ones(11), A))
        assert p == pytest.approx(full.P_out[2], abs=1e-12)
        assert c == pytest.approx(full.C_out[0, 1], abs=1e-10)


def test_mac_relu_equals_the_unpartitioned_circuit():
    ptm = cap.ptm_from_function(circuits.mac_relu_circuit, 11)
    A = np.zeros((4, 11))
    A[0, :4] = A[1, 4:9] = A[2, 9] = A[3, 10] = 1                  # R is with the X inputs
    rng = np.random.default_rng(1)
    X, W = rng.random((2, 8, 4))
    P_F, scc = circuits.mac_relu(X, W)
    for x, w, p, c in zip(X, W, P_F, scc, strict=True):
        full = cap.analyze(ptm, [*w, *x, .5, .5, .5], model=(np.ones(11), A))
        assert p == pytest.approx(full.P_out[2], abs=1e-12)
        assert c == pytest.approx(full.C_out[0, 1], abs=1e-10)


def test_partitions_satisfy_definition_2():
    sobel = without_selects(cap.ptm_from_function(circuits.sobel_circuit, 11), 3)
    top = without_selects(cap.ptm_from_function(circuits.sobel_layer_1_top, 8), 2)
    mac = without_selects(cap.ptm_from_function(circuits.mac_relu_circuit, 11), 2)
    cap.check_partition(sobel, circuits.SOBEL_GROUPS)
    cap.check_partition(top, circuits.SOBEL_TOP_GROUPS)
    cap.check_partition(mac, circuits.mac_relu_groups(4))


def test_sobel_layer_1_outputs_need_their_own_analysis():
    ptm = without_selects(cap.ptm_from_function(sobel_with_layer_1, 11), 3)
    with pytest.raises(ValueError, match="not all in one group"):
        cap.check_partition(ptm, circuits.SOBEL_GROUPS)


def test_input_mv_entries_table_5():
    assert sum(len(ptm) for ptm in circuits.prepare_sobel()[0].ptms) == 24
    assert sum(2**len(group) for group in circuits.mac_relu_groups(128)) == 1024


def test_sobel_target_eq_30():
    x1, x2, x3, x4, _, x6, x7, x8, x9 = x = np.random.default_rng(2).random(9)
    expected = (abs((x1 + 2*x2 + x3) - (x7 + 2*x8 + x9)) + abs((x1 + 2*x4 + x7) - (x3 + 2*x6 + x9))) / 8
    assert circuits.sobel_target([x])[0] == pytest.approx(expected)


def test_sobel_ignores_the_center_pixel():
    X = np.random.default_rng(3).random((5, 9))
    Y = X.copy()
    Y[:, 4] = 0
    np.testing.assert_array_equal(circuits.sobel(X), circuits.sobel(Y))
    np.testing.assert_array_equal(circuits.sobel_target(X), circuits.sobel_target(Y))


def test_mac_relu_target_eq_32():
    X, W = np.random.default_rng(4).random((2, 50, 8))
    bipolar = np.maximum(0, np.sum((2*W - 1) * (2*X - 1), axis=1)) / 8
    np.testing.assert_allclose(2 * circuits.mac_relu_target(X, W) - 1, bipolar, atol=1e-14)
    assert (bipolar == 0).any() and (bipolar > 0).any()                         # both sides of the max


def test_constant_signals_have_no_scc():
    P_F, scc = circuits.sobel(np.zeros((1, 9)))
    assert P_F[0] == 0 and np.isnan(scc[0])
    P_F, scc = circuits.mac_relu(np.ones((1, 2)), np.ones((1, 2)))
    assert P_F[0] == 1 and np.isnan(scc[0])


@pytest.mark.parametrize("f", [circuits.sobel, circuits.sobel_target])
@pytest.mark.parametrize("X", [np.full(9, .5), np.full((2, 8), .5), np.full((2, 9), 1.5),
                               np.full((2, 9), np.nan), np.empty((0, 9))])
def test_sobel_rejects_invalid_inputs(f, X):
    with pytest.raises(ValueError):
        f(X)


@pytest.mark.parametrize("f", [circuits.mac_relu, circuits.mac_relu_target])
@pytest.mark.parametrize("X_shape, W_shape, value, message", [
    ((2, 3), (2, 3), .5, "power of 2"),
    ((2, 4), (2, 2), .5, "shape"),
    ((1, 4), (2, 4), .5, "shape"),                  # must not broadcast
    ((4,), (4,), .5, "one row per sample"),
    ((2, 4), (2, 4), -.1, "outside"),
])
def test_mac_relu_rejects_invalid_inputs(f, X_shape, W_shape, value, message):
    with pytest.raises(ValueError, match=message):
        f(np.full(X_shape, value), np.full(W_shape, value))
