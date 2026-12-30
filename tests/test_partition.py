"""Partitioned analysis must equal the analysis of the whole circuit."""
import numpy as np
import pytest

import cap


def mux(a, b, s):
    return (a & (1 ^ s)) | (b & s)


def reconvergent(x1, x2, x3, x4, s):
    """CI for X1 and X2 only. X3 and X4 fan out, and both groups contain them."""
    z = mux(x1 & x3, x2 | x4, s)
    return z ^ x4, x3 | x4


def three_way(x1, x2, x3, x4, s1, s2):
    """X2 is in all three groups, and marginal {X1, X2} is in two of them."""
    return mux(mux(x1 ^ x2, x2 & x3 & x1, s1), x4 | x2, s2)


CIRCUITS = [(reconvergent, 4, [(0, 2, 3), (1, 2, 3)], 1), (three_way, 4, [(0, 1), (2, 1, 0), (1, 3)], 2)]


def full_ptm(f, n, selects):
    ptm = cap.ptm_from_function(f, n + selects)
    for j in range(n + selects - 1, n - 1, -1):
        ptm = cap.average_out_input(ptm, j, .5)
    return ptm


@pytest.mark.parametrize("f, n, groups, selects", CIRCUITS)
def test_equals_the_unpartitioned_circuit(f, n, groups, selects):
    ptm, ptms = full_ptm(f, n, selects), cap.group_ptms(f, n, groups, selects)
    cap.check_partition(ptm, groups)
    rng = np.random.default_rng(0)
    for _ in range(10):
        model = rng.choice([-1, 1], n), rng.dirichlet(np.ones(3), n).T
        P = rng.random((2, 3, n))
        r = cap.analyze(ptms, P, model=model, groups=groups)
        assert r.p_out.shape == (2, 3, ptm.shape[1])
        for i in np.ndindex(2, 3):
            full = cap.analyze(ptm, P[i], model=model)
            np.testing.assert_allclose(r.p_out[i], full.p_out, atol=1e-13)
            np.testing.assert_allclose(r.C_out[i], full.C_out, atol=1e-9)
            by_rns = cap.analyze(ptms, P[i], model=model, groups=groups, mv_method="by_rns")
            np.testing.assert_allclose(by_rns.p_out, full.p_out, atol=1e-13)


def test_target_scc_matrix_with_groups():
    """C_in describes all inputs, also with groups."""
    f, n, groups, selects = CIRCUITS[0]
    C = np.eye(4); C[0, 2] = C[2, 0] = -.4; C[1, 3] = C[3, 1] = .7
    r = cap.analyze(cap.group_ptms(f, n, groups, selects), [.3, .8, .6, .5], C_in=C, groups=groups)
    full = cap.analyze(full_ptm(f, n, selects), [.3, .8, .6, .5], model=r.model)
    np.testing.assert_allclose(r.p_out, full.p_out, atol=1e-13)


def test_one_group_is_the_whole_analysis():
    f = lambda x, y, z: (x ^ y) & z
    np.testing.assert_array_equal(cap.group_ptms(f, 3, [(0, 1, 2)])[0], cap.ptm_from_function(f, 3))


def test_group_ptms_are_rows_of_the_full_ptm():
    full = full_ptm(reconvergent, 4, 1)
    first, second = cap.group_ptms(reconvergent, 4, [(0, 2, 3), (1, 2, 3)], selects=1)
    np.testing.assert_array_equal(first, full[[0, 1, 2, 3, 8, 9, 10, 11]])          # X2 = 0
    np.testing.assert_array_equal(second, full[:8])                                 # X1 = 0


@pytest.mark.parametrize("f, n, groups", [
    (lambda x, y: x ^ y, 2, [(0,), (1,)]),
    (lambda x, y, z: x & y & z, 3, [(0, 1), (1, 2), (0, 2)]),       # every pair is in a group, but not xyz
])
def test_invalid_partition_is_rejected(f, n, groups):
    with pytest.raises(ValueError, match="depends on the joint probability"):
        cap.check_partition(cap.ptm_from_function(f, n), groups)


@pytest.mark.parametrize("groups, message", [
    ([(0, 1)], "not in any group"), ([(0, 1), (2, 2)], "different"), ([(0, 1), (2, 3)], "from 0 to 2"),
    ([(0, 1), (-1, 2)], "from 0 to 2"), ([(0, 1, 2), ()], "different"),
])
def test_invalid_groups_are_rejected(groups, message):
    with pytest.raises(ValueError, match=message):
        cap.group_ptms(lambda x, y, z: x & y & z, 3, groups)


def test_circuit_with_invalid_outputs_is_rejected():
    with pytest.raises(ValueError, match="0 or 1"):
        cap.group_ptms(lambda x: ~x, 1, [(0,)])


@pytest.mark.parametrize("ptm, groups, message", [
    ([np.eye(2)], [(0, 1)], "has 2 inputs but its PTM has 1"),
    ([np.eye(4)], [(0, 1), (1,)], "one PTM per group"),
    (np.eye(4), [(0, 1)], "one PTM per group"),                     # the full PTM instead of a list
    ([np.eye(2), np.full((2, 4), .25)], [(0,), (1,)], "numbers of outputs"),
    ([np.eye(2)], [(0,)], "not in any group"),
])
def test_ptms_must_match_the_groups(ptm, groups, message):
    with pytest.raises(ValueError, match=message):
        cap.analyze(ptm, [.5, .5], model=([1, 1], np.eye(2)), groups=groups)


@pytest.mark.parametrize("mv_method", ["copula", "by_rns"])
def test_prepared_circuit_equals_analyze_and_does_the_setup_once(monkeypatch, mv_method):
    groups, C = [(0, 2), (1, 2)], np.array([[1, 0, .5], [0, 1, .5], [.5, .5, 1]])
    ptms = cap.group_ptms(mux, 3, groups)
    circuit = cap.PreparedCircuit(ptms, C_in=C, groups=groups, mv_method=mv_method)
    points = np.random.default_rng(0).random((5, 3))
    expected = [cap.analyze(ptms, P, model=circuit.model, groups=groups, mv_method=mv_method)
                for P in points]

    def fail(*args, **kwargs):
        raise AssertionError("setup ran again")

    for name in ("solve_sng_model", "check_sng_model", "check_ptm", "not_yet_counted", "FHCopula"):
        monkeypatch.setattr(f"cap.analysis.{name}", fail)
    ptms[0][:] = 0                                      # the prepared circuit keeps its own copy
    for P, r in zip(points, expected, strict=True):
        np.testing.assert_array_equal(circuit(P).p_out, r.p_out)
        np.testing.assert_array_equal(circuit(P).C_out, r.C_out)


def test_prepared_circuit_checks_each_input():
    circuit = cap.PreparedCircuit(np.eye(4), model=([1, 1], np.eye(2)))
    for P in ([.5, 1.5], [.5, .5, .5], .5):
        with pytest.raises(ValueError):
            circuit(P)
    with pytest.raises(ValueError, match="read-only"):
        circuit([.5, .5]).model[1][0, 0] = 0            # it is shared by all results
