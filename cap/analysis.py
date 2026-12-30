"""The CAP procedure from the input model to the output statistics, Section II."""
from dataclasses import dataclass
from functools import partial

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

    To call this many times with only P changing, prepare the circuit once with `PreparedCircuit`.
    """
    check_probabilities(P, _num_inputs(C_in, model))        # before the solver, which can be slow
    return PreparedCircuit(ptm, C_in, model, mv_method, groups)(P)


class PreparedCircuit:
    """The part of `analyze` that does not depend on P, done once.

    PreparedCircuit(ptm, C_in, model, mv_method, groups)(P) equals analyze(ptm, P, C_in, model,
    mv_method, groups). The arguments are described there. This checks the PTMs and the model, solves
    for the model if C_in is given, lists the copula terms (15) of every group, and finds the
    marginals that an earlier group already counted.
    """

    def __init__(self, ptm, C_in=None, model=None, mv_method="copula", groups=None):
        if mv_method not in ("copula", "by_rns"):
            raise ValueError(f'mv_method must be "copula" or "by_rns", got {mv_method!r}')
        self.n = _num_inputs(C_in, model)
        # Check everything before the solver, which can be slow.
        if groups is None:
            ptm, n, self.m = check_ptm(ptm)
            if n != self.n:
                raise ValueError(f"the circuit has {n} inputs but the SNG model has {self.n} SNs")
            ptms, groups = [ptm], [list(range(n))]          # one group with all inputs
        else:
            groups = check_groups(groups, self.n)
            ptms, self.m = _check_group_ptms(ptm, groups)
        s, A = check_sng_model(*(solve_sng_model(C_in) if model is None else model))
        s.flags.writeable = A.flags.writeable = False       # every result returns these arrays
        self.model = s, A
        self.ptms = [ptm.copy() for ptm in ptms]            # the caller may change the originals
        self.groups = groups
        self._new = not_yet_counted(groups)
        if mv_method == "copula":
            self._input_mvs = [partial(mv_from_copula, FHCopula(s[g], A[:, g])) for g in groups]
        else:
            self._input_mvs = [partial(mv_by_rns, s[g], A[:, g]) for g in groups]

    def __call__(self, P):
        """The `CAPResult` for the input probabilities P, of shape (..., n)."""
        P = check_probabilities(P, self.n)
        v_out = 0
        for M_i, group, new, input_mv in zip(self.ptms, self.groups, self._new, self._input_mvs,
                                             strict=True):
            v_out = v_out + mv_to_dv(np.where(new, input_mv(P[..., group]), 0)) @ M_i
        p_out = dv_to_mv(v_out)
        bit = 1 << np.arange(self.m - 1, -1, -1)            # MV index of each P_Z, Z1 first
        P_out = p_out[..., bit]
        C_out = scc_matrix(P_out, p_out[..., bit[:, None] | bit])
        return CAPResult(P_out, C_out, p_out, self.model)


def _num_inputs(C_in, model):
    """n, from whichever of C_in and model is given."""
    if (C_in is None) == (model is None):
        raise ValueError("give exactly one of C_in and model")
    return len(np.atleast_1d(C_in if model is None else model[0]))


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
