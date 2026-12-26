"""The CAP procedure from the input model to the output statistics, Section II."""
from dataclasses import dataclass

import numpy as np

from cap.copula import FHCopula, check_probabilities, check_sng_model, mv_from_copula
from cap.fast_mv import mv_by_rns
from cap.ptm import check_ptm
from cap.scc import scc_matrix
from cap.sng_model import solve_sng_model
from cap.vectors import dv_to_mv, mv_to_dv


@dataclass(frozen=True, eq=False)
class CAPResult:
    """Output of `analyze`. Z1 is first in P_out and C_out and most significant in p_out."""
    P_out: np.ndarray       # P_Z, one probability per output
    C_out: np.ndarray       # output SCC matrix; NaN for a constant output
    p_out: np.ndarray       # output MV, (26)
    model: tuple            # the SNG model (s, A) that was used


def analyze(ptm, P, C_in=None, model=None, mv_method="copula"):
    """Output probabilities and SCC matrix of a circuit: p_out = Q_m M_f^T Q_n^-1 p_in, (26).

    ptm: 2^n x 2^m PTM. P: the n input probabilities. Give exactly one of C_in, the target input
    SCC matrix, or model, an SNG model (s, A). C_in is passed to `solve_sng_model`, which raises
    ValueError if it finds no model. The result holds for the model it returns; other models can
    match the same C_in and give a different P_out. For other solver options, call
    `solve_sng_model` and pass its result as model.

    mv_method selects how the input MV is built. Both give the same MV.
      "copula": the paper's method, (15) and (19), with `FHCopula` and `mv_from_copula`.
      "by_rns": `mv_by_rns`, which is not in the paper. Use it for a dense A with many SNs.
    """
    if mv_method not in ("copula", "by_rns"):
        raise ValueError(f'mv_method must be "copula" or "by_rns", got {mv_method!r}')
    if (C_in is None) == (model is None):
        raise ValueError("give exactly one of C_in and model")
    ptm, n, m = check_ptm(ptm)          # before the solver, which can be slow
    P = check_probabilities(P, n)
    if P.ndim != 1:
        raise ValueError(f"P must be a vector, got shape {P.shape}")
    if C_in is not None:
        model = solve_sng_model(C_in)
    s, A = check_sng_model(*model)
    if s.size != n:
        raise ValueError(f"the PTM has {n} inputs but the SNG model has {s.size} SNs")
    if mv_method == "copula":
        p_in = mv_from_copula(FHCopula(s, A), P)
    else:
        p_in = mv_by_rns(s, A, P)
    p_out = dv_to_mv(ptm.T @ mv_to_dv(p_in))
    bit = 1 << np.arange(m - 1, -1, -1)             # MV index of each P_Z, Z1 first
    P_out = p_out[bit]
    C_out = scc_matrix(P_out, p_out[bit[:, None] | bit])
    return CAPResult(P_out, C_out, p_out, (s, A))
