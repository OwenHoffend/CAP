"""Partitioned analysis, Section IV: one small PTM and one input MV per group of inputs.

By (26) every entry of p_out is a weighted sum of input marginals. If the inputs are partitioned as in
Definition 2, only marginals whose inputs all lie in one group have nonzero weight, so

    p_out = Q_m sum_i M_i^T Q_ni^-1 p_in^(i).                              (35)

M_i holds the 2^ni rows of M_f where all inputs outside group i are 0, because column q of Q_n^-1 is
zero in every row with a 1 outside q. p_in^(i) holds the marginals of group i, with 0 for those that an
earlier group already counted. No joint probability across groups is ever formed. `cap.analyze` computes
this sum when it is given groups; this module builds and checks what it needs.

Groups are sequences of input numbers that count from 0 and may overlap. The first input of a group is
the most significant bit of its MV and PTM.
"""
import numpy as np

from cap.copula import input_patterns
from cap.ptm import average_out_input, check_ptm
from cap.vectors import dv_to_mv, mv_to_dv

WEIGHT_TOL = 1e-9   # a marginal with a smaller weight than this does not affect the output


def check_groups(groups, n):
    """Return the groups as lists, or raise ValueError if they do not cover inputs 0 to n - 1."""
    groups = [[int(j) for j in group] for group in groups]
    for group in groups:
        if not group or len(set(group)) != len(group) or not set(group) <= set(range(n)):
            raise ValueError(f"group {group} must hold different input numbers from 0 to {n - 1}")
    missing = set(range(n)).difference(*groups)
    if missing:
        raise ValueError(f"inputs {sorted(missing)} are not in any group")
    return groups


def _marginals(group):
    """The set of inputs in each MV entry of a group, in counting order."""
    return [frozenset(np.array(group)[q].tolist()) for q in input_patterns(len(group))]


def not_yet_counted(groups):
    """For each group, a mask of its MV entries: False for marginals that an earlier group contains."""
    counted, masks = set(), []
    for group in groups:
        marginals = _marginals(group)
        masks.append(np.array([q not in counted for q in marginals]))
        counted.update(marginals)
    return masks


def group_ptms(f, n, groups, selects=0):
    """The PTM M_i of each group: the rows of M_f where all inputs outside the group are 0.

    M_f itself is never built: f is evaluated only on the patterns that each group needs.

    f: the whole circuit. It takes n inputs followed by `selects` select inputs and returns one output,
    or a sequence with Z1 first. Unlike in `ptm_from_function`, each argument is an integer array with
    one entry per input pattern, so write f with &, | and ^ (1 ^ x for NOT) and not with `if`.

    Select inputs have probability 0.5 and are uncorrelated with all other inputs. They belong to no
    group and are averaged out, not set to 0. This evaluates f on 2^(ni + selects) patterns per group.
    """
    ptms = []
    for group in check_groups(groups, n):
        patterns = input_patterns(len(group) + selects).astype(int)
        inputs = [np.zeros(len(patterns), dtype=int) for _ in range(n)]
        for column, j in enumerate(group):
            inputs[j] = patterns[:, column]
        outputs = f(*inputs, *patterns[:, len(group):].T)
        outputs = outputs if isinstance(outputs, (tuple, list)) else [outputs]
        z = np.array([np.broadcast_to(output, len(patterns)) for output in outputs])
        if z.size == 0 or not np.isin(z, (0, 1)).all():
            raise ValueError("f must return outputs that are 0 or 1")
        m = len(z)
        ptm = np.zeros((len(patterns), 2**m))
        ptm[np.arange(len(patterns)), (1 << np.arange(m - 1, -1, -1)) @ z] = 1
        for j in range(len(group) + selects - 1, len(group) - 1, -1):
            ptm = average_out_input(ptm, j, 0.5)
        ptms.append(ptm)
    return ptms


def check_partition(ptm, groups):
    """Raise ValueError unless the circuit satisfies Definition 2 for these groups.

    ptm: the PTM of the whole circuit with the select inputs averaged out, so this is for circuits small
    enough to analyze without partitioning. It computes the weight of every input marginal in (26),
    Q_m M_f^T Q_n^-1, and rejects a nonzero weight on a marginal that no group contains.
    """
    ptm, n, _ = check_ptm(ptm)
    groups = check_groups(groups, n)
    # Reversing the order of the patterns turns Q^-1 into its transpose.
    weights = mv_to_dv(dv_to_mv(ptm).T[:, ::-1])[:, ::-1]          # row = output marginal
    allowed = set().union(*(_marginals(group) for group in groups))
    for q, weight in zip(_marginals(range(n)), np.abs(weights).max(axis=0), strict=True):
        if weight > WEIGHT_TOL and q not in allowed:
            raise ValueError(f"the output depends on the joint probability of inputs {sorted(q)}, "
                             "which are not all in one group")
