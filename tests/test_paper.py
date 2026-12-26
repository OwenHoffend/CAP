"""Acceptance tests: the code must reproduce the paper.

Expected values come from the paper's equations and tables, not from running the package.
Do not loosen a tolerance or change an expected value to make a test pass; ask Owen first.

Stages 2 to 4 skip until their modules exist, so the build can go one stage at a time:
    pytest -q -k Stage1
"""
import numpy as np
import pytest

import cap

FIG5_C = np.array([[1, -0.4, 0.3], [-0.4, 1, -0.3], [0.3, -0.3, 1]])          # (11)
FIG5_S = np.array([1, -1, 1])
FIG5_A = np.array([[1, 0.4, 0.3], [0, 0.6, 0.3], [0, 0, 0.4]])                 # n* x n
P3 = np.array([0.3, 0.8, 0.6])


def W(a, b):
    return max(a + b - 1, 0)


def xor_and(x1, x2, x3):                                                       # Fig. 2(a)
    return (x1 ^ x2) & x3


def sng_bitstreams(s, A, P, N, seed=0):
    """The MUX-based SNG of Section II-B, simulated directly."""
    rng = np.random.default_rng(seed)
    R = rng.random((A.shape[0], N))
    X = np.empty((len(P), N), dtype=bool)
    for j in range(len(P)):
        r = R[rng.choice(A.shape[0], size=N, p=A[:, j]), np.arange(N)]
        X[j] = (r if s[j] > 0 else 1 - r) < P[j]
    return X


class TestStage1Core:
    """Blocks (b) to (e): copula, MV, DV, PTM, output statistics."""

    @pytest.mark.parametrize("pxy, expected", [(0, -1), (1/8, -0.5), (2/8, 0), (3/8, 0.5), (4/8, 1)])
    def test_scc_table_1(self, pxy, expected):
        assert cap.scc(0.5, 0.5, pxy) == pytest.approx(expected)

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_mv_dv_order_is_kronecker(self, n):
        """(23), (24): counting order with X1 as the most significant bit."""
        Q = np.array([[1.0]])
        for _ in range(n):
            Q = np.kron(Q, [[1, 1], [0, 1]])
        p = np.random.default_rng(n).random(2**n)
        np.testing.assert_allclose(cap.mv_to_dv(p), np.linalg.inv(Q) @ p, atol=1e-12)
        np.testing.assert_allclose(cap.dv_to_mv(p), Q @ p, atol=1e-12)

    def test_mv_dv_eq_25(self):
        px, py, pxy = 0.7, 0.4, 0.35
        np.testing.assert_allclose(cap.mv_to_dv(np.array([1, py, px, pxy])),
                                   [1 - px - py + pxy, py - pxy, px - pxy, pxy])

    def test_transform_needs_no_dense_matrix(self):
        """Appendix: n 2^(n-1) subtractions. A dense 2^18 x 2^18 matrix would need about 550 GB."""
        p = np.random.default_rng(0).random(2**18)
        np.testing.assert_allclose(cap.dv_to_mv(cap.mv_to_dv(p)), p, atol=1e-6)

    def test_input_mv_order_eq_18(self):
        c = cap.FHCopula([1, 1, 1], np.eye(3))                                 # product copula
        a, b, d = P3
        np.testing.assert_allclose(cap.mv_from_copula(c, P3), [1, d, b, b*d, a, a*d, a*b, a*b*d])

    @pytest.mark.parametrize("P", [P3, [0.2, 0.3, 0.4]])                       # the second hits max(.., 0)
    def test_copula_eq_17(self, P):
        p1, p2, p3 = P
        expected = (0.12 * W(p2, min(p1, p3)) + 0.28 * W(p1, p2) * p3 + 0.18 * min(p1, p3) * p2
                    + 0.18 * W(p2, p3) * p1 + 0.24 * p1 * p2 * p3)
        assert cap.FHCopula(FIG5_S, FIG5_A)(P) == pytest.approx(expected)

    @pytest.mark.parametrize("c", [-1, -0.3, 0, 0.6, 1])
    def test_two_inputs_interpolate(self, c):
        """End of Section II-C, matching [12]."""
        A = np.array([[1, abs(c)], [0, 1 - abs(c)]])
        x, y = 0.7, 0.4
        bound = min(x, y) if c >= 0 else W(x, y)
        got = cap.FHCopula([1, 1 if c >= 0 else -1], A)([x, y])
        assert got == pytest.approx(abs(c) * bound + (1 - abs(c)) * x * y)
        assert cap.scc(x, y, got) == pytest.approx(c)

    def test_ptm_and_gate_eq_20(self):
        np.testing.assert_array_equal(cap.ptm_from_function(lambda x, y: x & y, 2),
                                      [[1, 0], [1, 0], [1, 0], [0, 1]])

    def test_two_gate_circuit_eq_29(self):
        r = cap.analyze(cap.ptm_from_function(xor_and, 3), P3, model=([1, 1, 1], np.ones((1, 3))))
        p1, p2, p3 = P3
        np.testing.assert_allclose(r.P_out, [min(p2, p3) + min(p1, p3) - 2 * min(p1, p2, p3)])

    def test_output_order_with_two_outputs(self):
        """Different output probabilities, so swapped outputs are caught."""
        r = cap.analyze(cap.ptm_from_function(lambda x, y: (x & y, x | y), 2), [0.7, 0.4],
                        model=([1, 1], np.eye(2)))
        np.testing.assert_allclose(r.P_out, [0.28, 0.82])
        np.testing.assert_allclose(r.C_out, [[1, 1], [1, 1]], atol=1e-9)

    def test_against_bitstreams(self):
        """The model is exact for the SNG: compare all 8 pattern probabilities."""
        N = 2**20
        X = sng_bitstreams(FIG5_S, FIG5_A, P3, N)
        measured = np.bincount(4 * X[0] + 2 * X[1] + X[2], minlength=8) / N
        model = cap.mv_to_dv(cap.mv_from_copula(cap.FHCopula(FIG5_S, FIG5_A), P3))
        np.testing.assert_allclose(model, measured, atol=0.003)


def implied_C(s, A):
    C = np.asarray(A).T @ np.asarray(A) * np.outer(s, s)                       # (12)
    np.fill_diagonal(C, 1)
    return C


class TestStage2SngModel:
    """Block (a): find (s, A) for a given C_in, i.e. (13)."""

    @pytest.fixture(autouse=True)
    def needs_solver(self):
        if not hasattr(cap, "solve_sng_model"):
            pytest.skip("stage 2 not built yet")

    @pytest.mark.parametrize("C, n_star", [
        (np.eye(3), 3),
        (np.ones((3, 3)), 1),
        (np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]]), 1),
        (np.array([[1, .5, .5], [.5, 1, 0], [.5, 0, 1]]), 2),                  # Table III, last row
        (np.array([[1, .5, .5], [.5, 1, .5], [.5, .5, 1]]), 2),
        (FIG5_C, 3),
    ])
    def test_known_matrices(self, C, n_star):
        s, A = cap.solve_sng_model(C)
        assert A.shape == (n_star, len(C))
        assert (A >= 0).all()
        np.testing.assert_allclose(A.sum(axis=0), 1)
        np.testing.assert_allclose(implied_C(s, A), C, atol=1e-5)

    def test_random_ld_matrices(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            n = rng.integers(2, 6)
            s, A = rng.choice([-1, 1], n), rng.dirichlet(np.ones(n) * 0.5, n).T
            C = implied_C(s, A)
            np.testing.assert_allclose(implied_C(*cap.solve_sng_model(C)), C, atol=1e-5)

    @pytest.mark.parametrize("C", [
        [[1, .9, .9], [.9, 1, 0], [.9, 0, 1]],                                 # magnitudes impossible
        [[1, .3, .3], [.3, 1, -.3], [.3, -.3, 1]],                             # signs contradict
    ])
    def test_non_ld_is_rejected(self, C):
        with pytest.raises(ValueError):
            cap.solve_sng_model(np.array(C))

    def test_ld_matrix_with_a_zero_uses_the_fh_model(self):
        """sc_sim2 sent this LD matrix to the Gaussian copula and returned 0.3308."""
        C = np.array([[1, .5, .5], [.5, 1, 0], [.5, 0, 1]])
        r = cap.analyze(cap.ptm_from_function(lambda a, b, c: a & b & c, 3), [.5, .6, .7], C_in=C)
        assert r.P_out[0] == pytest.approx(0.325, abs=1e-5)


class TestStage3CaseStudies:
    """Section III-A, III-B: partitioned closed forms, and Table IV."""

    @pytest.fixture(autouse=True)
    def needs_circuits(self):
        self.c = pytest.importorskip("cap.circuits", reason="stage 3 not built yet")

    def test_sobel_partition_matches_the_full_model(self):
        """(34) from two-input copulas equals one 8-input analysis (6 pixels + 2 selects)."""
        def top(x1, x7, x2, x8, x3, x9, s1, s2):
            mux = lambda a, b, s: b if s else a
            w1, w2 = mux(mux(x1, x3, s1), x2, s2), mux(mux(x7, x9, s1), x8, s2)
            return w1 & w2
        rng = np.random.default_rng(5)
        A = np.zeros((3, 8)); A[0, :6] = A[1, 6] = A[2, 7] = 1
        for _ in range(5):
            x = rng.random(6)
            full = cap.analyze(cap.ptm_from_function(top, 8), [*x, .5, .5], model=(np.ones(8), A)).P_out[0]
            assert full == pytest.approx((min(x[0], x[1]) + 2 * min(x[2], x[3]) + min(x[4], x[5])) / 4)

    def test_sobel_uniform_table_4(self):
        """Paper: RMSE 0.172, average SCC 0.58, from one draw of 500 windows.
        Over many draws the RMSE is 0.166 (s.d. 0.005) and the SCC 0.60 (s.d. 0.02)."""
        X = np.random.default_rng(0).random((20000, 9))
        P_F, scc = self.c.sobel(X)
        assert np.sqrt(np.mean((P_F - self.c.sobel_target(X))**2)) == pytest.approx(0.166, abs=0.003)
        assert np.mean(scc) == pytest.approx(0.60, abs=0.01)

    @pytest.mark.parametrize("name, rmse, avg_scc", [("beta", 0.117, 0.33), ("uniform", 0.244, 0.0)])
    def test_mac_relu_table_4(self, name, rmse, avg_scc):
        rng = np.random.default_rng(1)
        draw = (lambda: rng.beta(3.5, 1, (500, 128))) if name == "beta" else (lambda: rng.random((500, 128)))
        X, V = draw(), draw()
        P_F, scc = self.c.mac_relu(X, V)
        assert np.sqrt(np.mean((P_F - self.c.mac_relu_target(X, V))**2)) == pytest.approx(rmse, abs=0.002)
        assert np.mean(scc) == pytest.approx(avg_scc, abs=0.006)


class TestStage4Sequential:
    """Section III-C: the synchronizer."""

    @pytest.fixture(autouse=True)
    def needs_sequential(self):
        self.q = pytest.importorskip("cap.sequential", reason="stage 4 not built yet")

    def output_scc(self, depth, c, x=0.5, y=0.5):
        pxy = x*y + (c * (min(x, y) - x*y) if c >= 0 else c * (x*y - W(x, y)))
        v_in = cap.mv_to_dv(np.array([1, y, x, pxy]))
        p = cap.dv_to_mv(self.q.synchronizer_ptm(depth, v_in).T @ v_in)
        assert p[2] == pytest.approx(x) and p[1] == pytest.approx(y)          # it preserves P_X, P_Y
        return cap.scc(p[2], p[1], p[3])

    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_fully_anticorrelated_fig_11(self, depth):
        """Paper: 0.33 at depth 1 and 0.71 at depth 3."""
        assert self.output_scc(depth, -1) == pytest.approx((2*depth - 1) / (2*depth + 1))

    @pytest.mark.parametrize("depth", [1, 3])
    def test_already_correlated(self, depth):
        """v01 = v10 = 0, so the state never changes and pi is 0/0 in the closed form."""
        assert self.output_scc(depth, 1) == pytest.approx(1)

    def test_unequal_inputs(self):
        """The PTM must be recomputed for every input; sc_sim2's sweep froze it (0.9749)."""
        self.output_scc(2, -1, 0.7, 0.4)
        assert self.output_scc(2, 0, 0.7, 0.4) == pytest.approx(0.995231, abs=1e-6)
