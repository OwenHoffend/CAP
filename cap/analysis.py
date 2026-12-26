"""The CAP procedure from the input model to the output statistics, Section II."""
from dataclasses import dataclass

import numpy as np

from cap.copula import FHCopula, check_probabilities, check_sng_model, mv_from_copula
from cap.fast_mv import mv_by_rns
from cap.partition import check_groups, not_yet_counted
from cap.ptm import check_ptm
from cap.scc import scc_matrix
from cap.sng_model import solve_sng_model
from cap.vectors import dv_to_mv, mv_to_dv


@dataclass(frozen=True, eq=False)
class CAPResult:
    """Output of `analyze`. Z1 is first in P_out and C_out and most significant in p_out.

    If P had shape (..., n), the arrays have the same leading axes.
    """
    P_out: np.ndarray       # P_Z, one probability per output
    C_out: np.ndarray       # output SCC matrix; NaN for a constant output
    p_out: np.ndarray       # output MV, (26)
    model: tuple            # the SNG model (s, A) that was used


def analyze(ptm, P, C_in=None, model=None, mv_method="copula", groups=None):
    """Output probabilities and SCC matrix of a circuit: p_out = Q_m M_f^T Q_n^-1 p_in, (26).

    ptm: 2^n x 2^m PTM. P: the n input probabilities, or an array of shape (..., n) to analyze many
    points at once. Give exactly one of C_in, the target input SCC matrix, or model, an SNG model
    (s, A). C_in is passed to `solve_sng_model`, which raises ValueError if it finds no model. The
    result holds for the model it returns; other models can match the same C_in and give a different
    P_out. For other solver options, call `solve_sng_model` and pass its result as model.

    mv_method selects how the input MV is built. Both give the same MV.
      "copula": the paper's method, (15) and (19), with `FHCopula` and `mv_from_copula`.
      "by_rns": `mv_by_rns`, which is not in the paper. Use it for a dense A with many SNs. It takes
        one point at a time.

    groups: optional partition of the inputs (Section IV), one sequence of input numbers per group,
    counting from 0. Then ptm is the list of group PTMs from `group_ptms`, and
    p_out = Q_m sum_i M_i^T Q_ni^-1 p_in^(i), (35). P, C_in and model still describe all
    n inputs. The result is wrong if the circuit does not satisfy Definition 2 for these groups. The
    group PTMs do not show this; `check_partition` tests it on the PTM of a small circuit.
    """
    if mv_method not in ("copula", "by_rns"):
        raise ValueError(f'mv_method must be "copula" or "by_rns", got {mv_method!r}')
    if (C_in is None) == (model is None):
        raise ValueError("give exactly one of C_in and model")
    # Check everything before the solver, which can be slow.
    if groups is None:
        ptm, n, m = check_ptm(ptm)
        ptms, groups = [ptm], [list(range(n))]          # one group with all inputs
        P = check_probabilities(P, n)
    else:
        P = np.asarray(P, dtype=float)
        n = P.shape[-1] if P.ndim else 0
        P, groups = check_probabilities(P, n), check_groups(groups, n)
        ptms, m = _check_group_ptms(ptm, groups)
    if C_in is not None:
        model = solve_sng_model(C_in)
    s, A = check_sng_model(*model)
    if s.size != n:
        raise ValueError(f"the circuit has {n} inputs but the SNG model has {s.size} SNs")
    v_out = 0
    for M_i, group, new in zip(ptms, groups, not_yet_counted(groups), strict=True):
        if mv_method == "copula":
            p_in = mv_from_copula(FHCopula(s[group], A[:, group]), P[..., group])
        else:
            p_in = mv_by_rns(s[group], A[:, group], P[..., group])
        v_out = v_out + mv_to_dv(np.where(new, p_in, 0)) @ M_i
    p_out = dv_to_mv(v_out)
    bit = 1 << np.arange(m - 1, -1, -1)             # MV index of each P_Z, Z1 first
    P_out = p_out[..., bit]
    C_out = scc_matrix(P_out, p_out[..., bit[:, None] | bit])
    return CAPResult(P_out, C_out, p_out, (s, A))


def _check_group_ptms(ptms, groups):
    """Return (group PTMs as float arrays, m), or raise ValueError if they do not fit the groups."""
    if len(ptms) != len(groups):
        raise ValueError(f"with groups, ptm must be a list with one PTM per group from `group_ptms`; "
                         f"got {len(ptms)} for {len(groups)} groups")
    checked = [check_ptm(ptm) for ptm in ptms]
    for (_, n_i, m), group in zip(checked, groups, strict=True):
        if n_i != len(group):
            raise ValueError(f"group {group} has {len(group)} inputs but its PTM has {n_i}")
        if m != checked[0][2]:
            raise ValueError("the group PTMs have different numbers of outputs")
    return [ptm for ptm, _, _ in checked], checked[0][2]
