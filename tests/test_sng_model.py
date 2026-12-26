"""Tests of the SNG model solver that go beyond the paper: edge cases and invalid inputs."""
import numpy as np
import pytest

import cap
from cap.sng_model import _drop_tiny_entries, _refined


def implied_C(s, A):
    C = A.T @ A * np.outer(s, s)                                        # (12)
    np.fill_diagonal(C, 1)
    return C


@pytest.mark.parametrize("C, reason", [
    ([[1, .9, .9], [.9, 1, 0], [.9, 0, 1]], "positive semidefinite"),
    ([[1, .7, .7], [.7, 1, 0], [.7, 0, 1]], "no SNG model found"),      # PSD, but .7 + .7 > 1
    ([[1, .3, .3], [.3, 1, -.3], [.3, -.3, 1]], "signs"),
    ([[1, .5], [.4, 1]], "symmetric"),
    ([[1, .5], [.5, .9]], "diagonal"),
    ([[1, 1.2], [1.2, 1]], "outside"),
    ([[1, np.nan], [np.nan, 1]], "outside"),
    ([[1, .5, 0], [.5, 1, 0]], "square"),
])
def test_unusable_matrices_are_rejected_with_the_reason(C, reason):
    with pytest.raises(ValueError, match=reason):
        cap.solve_sng_model(C)
    with pytest.raises(ValueError, match=reason):                       # analyze must not fall back
        cap.analyze(np.full((2**len(C), 2), .5), np.full(len(C), .5), C_in=C)


def test_single_sn():
    s, A = cap.solve_sng_model([[1]])
    assert s.tolist() == [1] and A.tolist() == [[1]]


def test_integer_matrices_give_one_rns_per_group():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = rng.integers(2, 8)
        group, signs = rng.integers(0, n, n), rng.choice([-1, 1], n)
        C = (group[:, None] == group) * np.outer(signs, signs)
        s, A = cap.solve_sng_model(C)
        assert len(A) == len(set(group)) and set(A.ravel()) <= {0, 1}
        np.testing.assert_array_equal(implied_C(s, A), C)


def test_separate_groups_do_not_share_an_rns():
    C = np.eye(4)
    C[0, 2] = C[2, 0] = -.5
    C[1, 3] = C[3, 1] = .25
    s, A = cap.solve_sng_model(C)
    assert not (A[:, [0, 2]].any(axis=1) & A[:, [1, 3]].any(axis=1)).any()
    np.testing.assert_allclose(implied_C(s, A), C, atol=1e-6)


def test_repeated_calls_agree_and_leave_the_input_alone():
    C = np.array([[1, -.4, .3], [-.4, 1, -.3], [.3, -.3, 1]])
    before = C.copy()
    (s1, A1), (s2, A2) = cap.solve_sng_model(C), cap.solve_sng_model(C)
    np.testing.assert_array_equal(A1, A2)
    np.testing.assert_array_equal(C, before)


def test_analyze_returns_the_model_it_used():
    C = np.array([[1, -.4, .3], [-.4, 1, -.3], [.3, -.3, 1]])
    ptm = cap.ptm_from_function(lambda a, b, c: (a, b, c), 3)           # wires: C_out = C_in
    r = cap.analyze(ptm, [.3, .8, .6], C_in=C)
    np.testing.assert_allclose(r.C_out, C, atol=1e-5)
    np.testing.assert_array_equal(cap.analyze(ptm, [.3, .8, .6], model=r.model).p_out, r.p_out)


def max_error(s, A, C):
    return np.abs(implied_C(s, A) - C).max()


def test_refinement_reaches_a_much_smaller_error():
    """On by default; refine=False gives the plain solution of (13), within tol = 1e-6."""
    rng = np.random.default_rng(4)
    refined, plain = [], []
    for _ in range(6):
        n = rng.integers(3, 6)
        s, A = rng.choice([-1, 1], n), rng.dirichlet(np.ones(n) * .5, n).T
        C = implied_C(s, A)
        (s1, A1), (s2, A2) = cap.solve_sng_model(C), cap.solve_sng_model(C, refine=False)
        np.testing.assert_array_equal(s1, s2)
        np.testing.assert_allclose(A1.sum(axis=0), 1)
        assert A1.shape == A2.shape and np.count_nonzero(A1) <= np.count_nonzero(A2)
        refined.append(max_error(s1, A1, C))
        plain.append(max_error(s2, A2, C))
    assert max(refined) <= 1e-12
    assert 1e-12 < max(plain) <= 1e-6


def test_refined_model_of_fig_5_reproduces_eq_17():
    a, b, c = P = [.3, .8, .6]
    r = cap.analyze(cap.ptm_from_function(lambda x, y, z: x & y & z, 3), P,
                    C_in=[[1, -.4, .3], [-.4, 1, -.3], [.3, -.3, 1]])
    W = lambda x, y: max(x + y - 1, 0)
    expected = (.12 * W(b, min(a, c)) + .28 * W(a, b) * c + .18 * min(a, c) * b
                + .18 * W(b, c) * a + .24 * a * b * c)
    assert r.P_out[0] == pytest.approx(expected, abs=1e-12)


def test_refinement_restores_a_dropped_entry_that_is_needed():
    """Dropping the 4e-7 entries gives SCC 1, within tol; the target needs them back."""
    e = 4e-7
    A = np.array([[1 - e, 1 - e], [e, 0], [0, e]])
    C = implied_C(np.ones(2), A)
    np.testing.assert_array_equal(_drop_tiny_entries(A, C, 1e-6)[0], [1, 1])
    np.testing.assert_allclose(_refined(A, C, 1e-6), A, rtol=1e-6)


def test_refinement_does_not_accept_a_matrix_that_is_not_ld():
    for refine in (True, False):
        with pytest.raises(ValueError):
            cap.solve_sng_model([[1, .7, .7], [.7, 1, 0], [.7, 0, 1]], refine=refine)
