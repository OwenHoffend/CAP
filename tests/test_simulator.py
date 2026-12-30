"""The bit-level simulator in experiments/sim.py."""
import numpy as np
import pytest

import cap
from cap import circuits, sequential
from experiments import case_studies, sim


@pytest.mark.parametrize("width", sim.TAPS)
def test_lfsr_has_the_full_period(width):
    """2^width steps return every state to itself, but 2^(width - 1) steps return none."""
    states = np.arange(2**width, dtype=np.uint32)
    steps = sim.lfsr_step(states, width)
    for _ in range(width - 1):
        steps = steps[steps]                                        # twice as many steps
    assert (steps != states).all()
    assert np.array_equal(steps[steps], states)


def test_lfsr_rejects_an_unknown_width():
    with pytest.raises(ValueError, match="width 40"):
        sim.lfsr_states(40, 1, 8, np.random.default_rng(0))


def test_sobel_over_a_full_period_equals_cap():
    """w = 6 and 3 selects give a 9-bit LFSR, so N = 512 has no random fluctuation, only rounding."""
    rng = np.random.default_rng(0)
    X = rng.random((700, 9))                                        # more than one chunk
    P_F = sim.simulate(circuits.sobel_circuit, np.delete(X, 4, axis=1), [0] * 8, 512, 6, 3, rng)
    np.testing.assert_allclose(P_F[:, 0], circuits.sobel(np.floor(X * 64) / 64)[0], atol=1e-12)


def test_mac_relu_over_a_full_period_equals_cap():
    rng = np.random.default_rng(1)
    X, W = rng.random((2, 5, 8))
    P, rns = np.hstack([W, X, np.full((5, 1), .5)]), [0] * 8 + [1] * 9
    out = sim.simulate(circuits.mac_relu_circuit, P, rns, 2**15, 6, 3, rng)
    np.testing.assert_allclose(out[:, 2], circuits.mac_relu(np.floor(X * 64) / 64, np.floor(W * 64) / 64)[0],
                               atol=1e-12)


def test_sng_model_bitstreams():
    s, A = [1, -1, 1], np.array([[1, .4, .3], [0, .6, .3], [0, 0, .4]])
    P = np.array([[.3, .8, .6], [.5, .5, .5]])
    X = sim.sng_model_bitstreams(s, A, P, 2**18, np.random.default_rng(2))
    patterns = 4 * X[0] + 2 * X[1] + X[2]
    for p, row in zip(P, patterns, strict=True):
        v = cap.mv_to_dv(cap.mv_from_copula(cap.FHCopula(s, A), p))
        np.testing.assert_allclose(np.bincount(row, minlength=8) / 2**18, v, atol=.005)


@pytest.mark.parametrize("depth", [1, 3])
def test_synchronizer(depth):
    v_in = np.array([.2, .3, .35, .15])
    patterns = np.random.default_rng(depth).choice(4, (100, 4096), p=v_in).astype(np.uint8)
    X, Y = patterns >> 1, patterns & 1
    ZX, ZY = sim.synchronizer(X, Y, depth)
    measured = np.bincount((2 * ZX + ZY).ravel(), minlength=4) / patterns.size
    np.testing.assert_allclose(measured, sequential.synchronizer_ptm(depth, v_in).T @ v_in, atol=.005)
    for z, x in ((ZX, X), (ZY, Y)):                                 # at most d of its 1s are missing
        late = x.sum(axis=1, dtype=int) - z.sum(axis=1, dtype=int)
        assert (0 <= late).all() and (late <= depth).all()


def test_measured_scc():
    X = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=np.uint8)
    np.testing.assert_allclose(sim.measured_scc(X, X[:1]), [1, 0])


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_vectorized_synchronizer_equals_analyze(depth):
    corners = [[0, 0], [1, 1], [0, 1], [1, .3], [.4, .4], [1e-9, .7]]
    P = np.vstack([corners, np.random.default_rng(0).random((20, 2))])
    joint, scc = case_studies.prepare_synchronizer(depth)(P)
    model = np.ones(2), np.eye(2)
    for i, p in enumerate(P):
        v_in = cap.mv_to_dv(cap.mv_from_copula(cap.FHCopula(*model), p))
        r = cap.analyze(sequential.synchronizer_ptm(depth, v_in), p, model=model)
        np.testing.assert_allclose(joint[i], r.p_out[3], atol=1e-14)
        np.testing.assert_allclose(scc[i], r.C_out[0, 1], atol=1e-12)


def test_synchronizer_simulation_agrees_with_cap():
    P = np.random.default_rng(1).random((200, 2))
    joint, _ = case_studies.prepare_synchronizer(2)(P)
    simulated, _ = case_studies.simulate_synchronizer(P, 2, 4096, np.random.default_rng(2))
    assert abs(np.mean(simulated - joint)) < .002
    np.testing.assert_allclose(simulated, joint, atol=.04)


def test_simulated_scc_agrees_with_cap():
    """Averaged over many runs of one input point away from 0 and 1, where the SCC is not sensitive."""
    rng, runs, N = np.random.default_rng(3), 200, 4096
    x, w = np.tile(rng.uniform(.2, .8, 9), (runs, 1)), rng.uniform(.2, .8, (1, 16)).repeat(runs, axis=0)
    y = rng.uniform(.2, .8, (1, 16)).repeat(runs, axis=0)
    p = np.tile([.6, .4], (runs, 1))
    x, w, y = (np.floor(p * 64) / 64 for p in (x, w, y))            # so that the SNGs do not round
    for simulated, expected in (
            (case_studies.simulate_sobel(x, N, rng), circuits.sobel(x)),
            (case_studies.simulate_mac_relu(y, w, N, rng), circuits.mac_relu(y, w)),
            (case_studies.simulate_synchronizer(p, 1, N, rng), case_studies.prepare_synchronizer(1)(p))):
        np.testing.assert_allclose(np.mean(simulated, axis=1), np.mean(expected, axis=1), atol=.02)
