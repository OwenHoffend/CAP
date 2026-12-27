"""Steady states, and the synchronizer against its definition and a bit-level simulation."""
import numpy as np
import pytest

import cap
from cap import sequential


def synchronizer_T(depth, v_in):
    """The tridiagonal state-transition matrix given in Section III-C."""
    v00, v01, v10, v11 = v_in
    s = 2 * depth + 1
    T = np.diag(np.full(s, v00 + v11)) + np.diag(np.full(s - 1, v01), 1) + np.diag(np.full(s - 1, v10), -1)
    T[0, 0] += v10
    T[-1, -1] += v01
    return T


def simulate(depth, X, Y):
    """The synchronizer cycle by cycle, holding 1s in two explicit queues."""
    held_x = held_y = 0
    out = np.empty((2, len(X)), dtype=int)
    for t, (x, y) in enumerate(zip(X.tolist(), Y.tolist(), strict=True)):
        zx, zy = x, y
        if x and not y:
            if held_y:
                held_y, zy = held_y - 1, 1
            elif held_x < depth:
                held_x, zx = held_x + 1, 0
        elif y and not x:
            if held_x:
                held_x, zx = held_x - 1, 1
            elif held_y < depth:
                held_y, zy = held_y + 1, 0
        out[:, t] = zx, zy
    return out


@pytest.mark.parametrize("T, expected", [
    ([[1]], [1]),
    ([[.9, .1], [.3, .7]], [.75, .25]),
    ([[0, 1], [1, 0]], [.5, .5]),                                   # periodic
    ([[.5, .5, 0], [0, .2, .8], [0, .4, .6]], [0, 1/3, 2/3]),       # state 1 is transient
])
def test_steady_state(T, expected):
    np.testing.assert_allclose(sequential.steady_state(T), expected, atol=1e-15)


def test_steady_state_of_random_fsms():
    rng = np.random.default_rng(0)
    for s in range(1, 9):
        T = rng.dirichlet(np.full(s, .3), s)
        pi = sequential.steady_state(T)
        np.testing.assert_allclose(pi @ T, pi, atol=1e-14)
        assert pi.sum() == pytest.approx(1) and (pi >= 0).all()


@pytest.mark.parametrize("T, message", [
    (np.eye(2), "not unique"),
    ([[1, 0, 0], [.5, 0, .5], [0, 0, 1]], "not unique"),
    ([[.5, .4], [0, 1]], "sum to 1"),
    ([[1.5, -.5], [0, 1]], "nonnegative"),
    ([[.5, .5]], "square"),
])
def test_steady_state_rejects(T, message):
    with pytest.raises(ValueError, match=message):
        sequential.steady_state(T)


@pytest.mark.parametrize("pi, ptms, message", [
    ([.5, .4], [np.eye(2)] * 2, "sums to 1"),
    ([.5, .5], [np.eye(2)] * 3, "one per state"),
    ([.5, .5], [np.eye(2), np.eye(4)], "equal shape"),
])
def test_sequential_ptm_rejects(pi, ptms, message):
    with pytest.raises(ValueError, match=message):
        sequential.sequential_ptm(pi, ptms)


@pytest.mark.parametrize("depth, v_in, message", [
    (0, [.25] * 4, "depth"), (1.5, [.25] * 4, "depth"), (1, [.5, .5], "4 entries"),
    (1, [.5, .5, .5, -.5], "distribution"), (1, [.25, .25, .25, .2], "distribution"),
])
def test_synchronizer_rejects(depth, v_in, message):
    with pytest.raises(ValueError, match=message):
        sequential.synchronizer_ptm(depth, v_in)


def test_synchronizer_state_ptms_depth_1():
    """The input/output labels of Fig. 10. Output patterns are 00, 01, 10, 11."""
    left, middle, right = (np.argmax(M, axis=1).tolist() for M in sequential._synchronizer_state_ptms(1))
    assert left == [0, 3, 2, 3]             # holds a 1 of X: 01 -> 11, and 10 passes because it is full
    assert middle == [0, 0, 0, 3]
    assert right == [0, 1, 3, 3]            # holds a 1 of Y


@pytest.mark.parametrize("depth", [1, 2, 5])
def test_closed_form_equals_the_general_steady_state(depth):
    rng = np.random.default_rng(depth)
    points = [*rng.dirichlet(np.ones(4), 20), [.5, .5, 0, 0], [.5, 0, .5, 0], [0, .5, .5, 0]]
    for v_in in points:
        pi = sequential.steady_state(synchronizer_T(depth, v_in))
        got = sequential._synchronizer_steady_state(depth, v_in[1], v_in[2])
        np.testing.assert_allclose(got, pi, atol=1e-13)


@pytest.mark.parametrize("v01, v10", [(0, 0), (1e-17, 0), (0, 1e-17), (1e-300, 1e-300), (1e-300, .5), (.5, 1e-300)])
def test_steady_state_at_the_limits(v01, v10):
    """No overflow, division by zero or NaN, also for a deep synchronizer."""
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        pi = sequential._synchronizer_steady_state(20, v01, v10)
    assert pi.shape == (41,) and (pi >= 0).all() and pi.sum() == pytest.approx(1)
    if v01 > v10:
        assert pi[-1] == pytest.approx(1)
    elif v10 > v01:
        assert pi[0] == pytest.approx(1)


def test_synchronizer_accepts_rounding_errors_in_v_in():
    v_in = np.array([.4, -1e-17, 1e-17, .6])
    np.testing.assert_allclose(sequential.synchronizer_ptm(2, v_in).T @ v_in, [.4, 0, 0, .6], atol=1e-15)


@pytest.mark.parametrize("depth, v_in", [(1, [.1, .4, .3, .2]), (3, [.2, .3, .35, .15])])
def test_synchronizer_against_bitstreams(depth, v_in):
    N = 200_000
    patterns = np.random.default_rng(depth).choice(4, N, p=v_in)
    zx, zy = simulate(depth, patterns >> 1, patterns & 1)
    measured = np.bincount(2 * zx + zy, minlength=4) / N
    np.testing.assert_allclose(sequential.synchronizer_ptm(depth, v_in).T @ v_in, measured, atol=0.006)


def test_synchronizer_in_analyze():
    """M_seq is used like any other PTM: SCC -1 becomes (2d - 1)/(2d + 1) at P = 0.5."""
    model, P = ([1, -1], np.ones((1, 2))), [.5, .5]
    v_in = cap.mv_to_dv(cap.mv_from_copula(cap.FHCopula(*model), P))
    r = cap.analyze(sequential.synchronizer_ptm(2, v_in), P, model=model)
    np.testing.assert_allclose(r.P_out, P)
    assert r.C_out[0, 1] == pytest.approx(3 / 5)
