"""CAP: Correlation Analysis Procedure for stochastic computing circuits.

X1 (or Z1) is the most significant bit of every input (or output) pattern.
"""
from cap.analysis import CAPResult, analyze
from cap.copula import FHCopula, mv_from_copula
from cap.fast_mv import mv_by_rns
from cap.ptm import average_out_input, ptm_from_function
from cap.scc import scc, scc_matrix
from cap.sng_model import solve_sng_model
from cap.vectors import dv_to_mv, mv_to_dv

__all__ = [
    "CAPResult", "FHCopula", "analyze", "average_out_input", "dv_to_mv", "mv_by_rns",
    "mv_from_copula", "mv_to_dv", "ptm_from_function", "scc", "scc_matrix", "solve_sng_model",
]
