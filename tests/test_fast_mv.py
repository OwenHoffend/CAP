"""`mv_by_rns` must give the same input MV as the paper's method, (15) and (19)."""
import numpy as np
import pytest

import cap

FIG5 = (np.array([1, -1, 1]), np.array([[1, .4, .3], [0, .6, .3], [0, 0, .4]]))


def paper_mv(s, A, P):
    return cap.mv_from_copula(cap.FHCopula(s, A), P)


@pytest.mark.parametrize("P", [(.3, .8, .6), (.2, .3, .4), (0, .5, 1), (1, 1, 1), (0, 0, 0)])
def test_fig_5(P):
    np.testing.assert_allclose(cap.mv_by_rns(*FIG5, P), paper_mv(*FIG5, P), atol=1e-14)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_random_models(n):
    """Fewer, equally many and more RNSs than SNs, with dense and sparse A."""
    rng = np.random.default_rng(n)
    for n_star in range(1, 7):
        for concentration in (.1, 1):
            s = rng.choice([-1, 1], n)
            A = rng.dirichlet(np.full(n_star, concentration), n).T
            P = rng.random(n)
            np.testing.assert_allclose(cap.mv_by_rns(s, A, P), paper_mv(s, A, P), atol=1e-13)


def test_dense_model_with_12_sns():
    """T = 12^12, about 9e12, so the paper's method cannot run. Check the MV against (12)."""
    rng = np.random.default_rng(0)
    n = 12
    s, A, P = rng.choice([-1, 1], n), rng.dirichlet(np.ones(n), n).T, rng.uniform(.1, .9, n)
    mv = cap.mv_by_rns(s, A, P)
    dv = cap.mv_to_dv(mv)
    assert mv[0] == pytest.approx(1) and dv.min() > -1e-12              # a valid distribution
    bit = 1 << np.arange(n - 1, -1, -1)
    np.testing.assert_allclose(mv[bit], P)
    C = A.T @ A * np.outer(s, s)
    np.fill_diagonal(C, 1)
    np.testing.assert_allclose(cap.scc_matrix(mv[bit], mv[bit[:, None] | bit]), C, atol=1e-10)


def test_analyze_gives_the_same_result_with_both_methods():
    ptm = cap.ptm_from_function(lambda a, b, c: ((a ^ b) & c, a | c), 3)
    r1 = cap.analyze(ptm, [.3, .8, .6], model=FIG5)                     # default: the paper's method
    r2 = cap.analyze(ptm, [.3, .8, .6], model=FIG5, mv_method="copula")
    r3 = cap.analyze(ptm, [.3, .8, .6], model=FIG5, mv_method="by_rns")
    np.testing.assert_array_equal(r1.p_out, r2.p_out)
    np.testing.assert_allclose(r3.p_out, r1.p_out, atol=1e-14)
    np.testing.assert_allclose(r3.C_out, r1.C_out, atol=1e-12)


def test_each_method_runs_only_its_own_code(monkeypatch):
    def fail(*args):
        raise AssertionError("wrong method used")
    ptm = cap.ptm_from_function(lambda a, b, c: a & b & c, 3)
    with monkeypatch.context() as m:
        m.setattr("cap.analysis.FHCopula", fail)
        cap.analyze(ptm, [.3, .8, .6], model=FIG5, mv_method="by_rns")
    with monkeypatch.context() as m:
        m.setattr("cap.analysis.mv_by_rns", fail)
        cap.analyze(ptm, [.3, .8, .6], model=FIG5)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="mv_method"):
        cap.analyze(np.eye(2), [.5], model=([1], [[1]]), mv_method="fast")


@pytest.mark.parametrize("s, A, P", [
    ([1, 0], np.eye(2), [.5, .5]),                  # not a sign
    ([1, 1], [[1, .5], [0, .4]], [.5, .5]),         # column does not sum to 1
    ([1, 1], np.eye(2), [.5]),                      # wrong number of probabilities
    ([1, 1], np.eye(2), [.5, 1.1]),                 # not a probability
    ([1, 1], np.eye(2), [[.5, .5]]),                # not a vector
])
def test_invalid_inputs_are_rejected(s, A, P):
    with pytest.raises(ValueError):
        cap.mv_by_rns(s, A, P)
