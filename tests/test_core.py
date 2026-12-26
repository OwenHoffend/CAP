"""Tests of the core that go beyond the paper: edge cases, invalid inputs and Table III."""
import numpy as np
import pytest

import cap

AND = cap.ptm_from_function(lambda x, y: x & y, 2)


@pytest.mark.parametrize("px, py, pxy", [(0, .5, 0), (1, .5, .5), (.5, 0, 0), (.5, 1, .5), (1, 1, 1),
                                         (1e-17, .5, 0)])
def test_scc_of_a_constant_is_nan(px, py, pxy):
    assert np.isnan(cap.scc(px, py, pxy))


@pytest.mark.parametrize("px, py, pxy", [(.5, .5, .6), (.7, .7, .3), (1.2, .5, .5), (np.nan, .5, .2),
                                         (.5, .5, np.nan)])
def test_scc_rejects_impossible_probabilities(px, py, pxy):
    with pytest.raises(ValueError):
        cap.scc(px, py, pxy)


def test_scc_of_arrays_equals_scc_of_each_entry():
    rng = np.random.default_rng(0)
    px, py = rng.random((6, 1)), rng.random(5)
    px[0], py[0] = 0, 1                                                 # include constants
    lower, upper = np.maximum(px + py - 1, 0), np.minimum(px, py)
    pxy = lower + rng.random((6, 5)) * (upper - lower)
    expected = [[cap.scc(px[i, 0], py[j], pxy[i, j]) for j in range(5)] for i in range(6)]
    np.testing.assert_array_equal(cap.scc(px, py, pxy), expected)
    assert isinstance(cap.scc(.5, .5, .3), float)


def test_scc_rejects_an_array_with_one_impossible_entry():
    with pytest.raises(ValueError, match="P_XY = 0.6"):
        cap.scc([.5, .5], .5, [.3, .6])


def test_constant_output_gives_nan_in_its_row_column_and_diagonal():
    ptm = cap.ptm_from_function(lambda x, y: (x, 0, y), 2)
    r = cap.analyze(ptm, [.3, .6], model=([1, 1], [[1, 1]]))
    np.testing.assert_allclose(r.P_out, [.3, 0, .6], atol=1e-15)
    nan = np.nan
    np.testing.assert_allclose(r.C_out, [[1, nan, 1], [nan, nan, nan], [1, nan, 1]])


W = lambda a, b: max(a + b - 1, 0)


@pytest.mark.parametrize("s, A, expected", [                            # Table III, in order
    ([1, 1, 1], np.eye(3), lambda a, b, c: a * b * c),
    ([1, 1, 1], [[1, 1, 1]], lambda a, b, c: min(a, b, c)),
    ([1, 1, 1], [[1, 1, 0], [0, 0, 1]], lambda a, b, c: min(a, b) * c),
    ([1, -1, 1], [[1, 1, 1]], lambda a, b, c: W(min(a, c), b)),
    ([1, 1, 1], [[.5, 1, 0], [.5, 0, 1]], lambda a, b, c: .5 * min(a, b) * c + .5 * min(a, c) * b),
])
@pytest.mark.parametrize("P", [(.5, .6, .7), (.9, .8, .3), (.1, .2, .3)])
def test_copulas_of_table_3(s, A, expected, P):
    assert cap.FHCopula(s, A)(P) == pytest.approx(expected(*P))


def test_terms_are_merged_as_in_eq_17():
    c = cap.FHCopula([1, -1, 1], [[1, .4, .3], [0, .6, .3], [0, 0, .4]])
    np.testing.assert_allclose(sorted(w for w, _ in c.terms), [.12, .18, .18, .24, .28])


@pytest.mark.parametrize("s, A", [
    ([1, 0], np.eye(2)),                        # not a sign
    ([1, 1, 1], np.eye(2)),                     # wrong number of SNs
    ([1, 1], [[1, .5], [0, .4]]),               # column does not sum to 1
    ([1, 1], [[1.5, 1], [-.5, 0]]),             # negative weight
    ([1, 1], [[1, 0], [.4, .6]]),               # transposed A
])
def test_invalid_sng_models_are_rejected(s, A):
    with pytest.raises(ValueError):
        cap.FHCopula(s, A)


@pytest.mark.parametrize("P", [[.5], [.5, 1.1], [.5, -.1], [.5, np.nan]])
def test_invalid_input_probabilities_are_rejected(P):
    with pytest.raises(ValueError):
        cap.analyze(AND, P, model=([1, 1], np.eye(2)))


def test_vector_length_must_be_a_power_of_two():
    with pytest.raises(ValueError):
        cap.mv_to_dv(np.ones(3))


def test_conversion_does_not_change_its_input():
    p = np.array([1, .4, .7, .35])
    cap.mv_to_dv(p)
    np.testing.assert_array_equal(p, [1, .4, .7, .35])


def test_vectors_of_many_samples_equal_one_sample_at_a_time():
    P = np.random.default_rng(0).random((2, 5, 3))
    c = cap.FHCopula([1, -1, 1], [[1, .4, .3], [0, .6, .3], [0, 0, .4]])
    mv = cap.mv_from_copula(c, P)
    dv = cap.mv_to_dv(mv)
    assert mv.shape == dv.shape == (2, 5, 8)
    for i in np.ndindex(2, 5):
        np.testing.assert_allclose(mv[i], cap.mv_from_copula(c, P[i]), atol=1e-15)
        np.testing.assert_allclose(dv[i], cap.mv_to_dv(mv[i]), atol=1e-15)
    np.testing.assert_allclose(cap.dv_to_mv(dv), mv, atol=1e-15)


def test_conversion_does_not_depend_on_the_memory_layout():
    v = np.random.default_rng(1).random((4, 8))
    for convert in (cap.mv_to_dv, cap.dv_to_mv):
        expected = [convert(row) for row in v]
        for layout in (np.asfortranarray(v), v.T.copy().T, v[:, ::-1].copy()[:, ::-1]):
            np.testing.assert_allclose(convert(layout), expected, atol=1e-15)


def test_a_column_vector_is_not_one_vector_per_row():
    with pytest.raises(ValueError, match="shape"):
        cap.mv_to_dv(np.ones((4, 1)))


def test_analyze_many_points_equals_one_point_at_a_time():
    ptm = cap.ptm_from_function(lambda a, b, c: ((a ^ b) & c, a | c), 3)
    model = [1, -1, 1], [[1, .4, .3], [0, .6, .3], [0, 0, .4]]
    P = np.random.default_rng(0).random((2, 5, 3))
    r = cap.analyze(ptm, P, model=model)
    assert (r.P_out.shape, r.C_out.shape, r.p_out.shape) == ((2, 5, 2), (2, 5, 2, 2), (2, 5, 4))
    for i in np.ndindex(2, 5):
        one = cap.analyze(ptm, P[i], model=model)
        np.testing.assert_allclose(r.p_out[i], one.p_out, atol=1e-15)
        np.testing.assert_allclose(r.P_out[i], one.P_out, atol=1e-15)
        np.testing.assert_allclose(r.C_out[i], one.C_out, atol=1e-12)


def test_by_rns_takes_one_point():
    with pytest.raises(ValueError, match="vector"):
        cap.analyze(AND, np.full((4, 2), .5), model=([1, 1], np.eye(2)), mv_method="by_rns")


@pytest.mark.parametrize("f", [lambda x, y: x + y, lambda x, y: ~(x & y),
                               lambda x, y: (x, y) if x else x])
def test_invalid_circuit_functions_are_rejected(f):
    with pytest.raises(ValueError):
        cap.ptm_from_function(f, 2)


def test_average_out_input_uses_probability_of_one():
    """A MUX with select probability 0.3; averaging must equal analyzing the select as an SN."""
    mux = cap.ptm_from_function(lambda s, x, y: y if s else x, 3)
    full = cap.analyze(mux, [.3, .2, .9], model=([1, 1, 1], np.eye(3)))
    reduced = cap.average_out_input(mux, 0, .3)
    assert reduced.shape == (4, 2)
    r = cap.analyze(reduced, [.2, .9], model=([1, 1], np.eye(2)))
    np.testing.assert_allclose(r.P_out, [.7 * .2 + .3 * .9])
    np.testing.assert_allclose(r.p_out, full.p_out)


@pytest.mark.parametrize("j", [0, 1, 2])
def test_average_out_each_input_position(j):
    ptm = cap.ptm_from_function(lambda a, b, c: ((a ^ b) & c, a | c), 3)
    P, keep = np.array([.3, .8, .6]), [i for i in range(3) if i != j]
    full = cap.analyze(ptm, P, model=(np.ones(3), np.eye(3)))
    r = cap.analyze(cap.average_out_input(ptm, j, P[j]), P[keep], model=(np.ones(2), np.eye(2)))
    np.testing.assert_allclose(r.p_out, full.p_out)


def test_analyze_needs_exactly_one_input_model():
    with pytest.raises(ValueError):
        cap.analyze(AND, [.5, .5])
    with pytest.raises(ValueError):
        cap.analyze(AND, [.5, .5], C_in=np.eye(2), model=([1, 1], np.eye(2)))


def test_analyze_rejects_a_matrix_that_is_not_a_ptm():
    with pytest.raises(ValueError):
        cap.analyze(AND * .5, [.5, .5], model=([1, 1], np.eye(2)))


def test_a_ptm_without_outputs_is_rejected():
    with pytest.raises(ValueError, match="at least 2 columns"):
        cap.analyze(np.ones((4, 1)), [.5, .5], model=([1, 1], np.eye(2)))


def test_analyze_checks_the_ptm_before_solving(monkeypatch):
    def fail(*args):
        raise AssertionError("the solver ran first")
    monkeypatch.setattr("cap.analysis.solve_sng_model", fail)
    with pytest.raises(ValueError, match="PTM"):
        cap.analyze(AND * .5, [.5, .5], C_in=np.eye(2))
