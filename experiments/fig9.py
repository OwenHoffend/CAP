"""Fig. 9: error of simulation relative to CAP, and both runtimes, versus bitstream length N.

MAC-ReLU circuit, Beta(3.5, 1) dataset. Run from the repository root: python -m experiments.fig9
"""
import numpy as np

from cap import circuits
from experiments.case_studies import simulate_mac_relu
from experiments.common import plt, rmse, runtime, save

LENGTHS = 2**np.arange(6, 14)       # 64 to 8192
SAMPLES, K = 500, 128


def main():
    rng = np.random.default_rng(0)
    timing_rng = np.random.default_rng(1)       # so that the number of repeats changes no data
    X, W = rng.beta(3.5, 1, (2, SAMPLES, K))
    P_F, _ = circuits.mac_relu(X, W)
    cap_time = runtime(lambda: circuits.mac_relu(X, W))
    errors, times = [], []
    for N in LENGTHS.tolist():
        errors.append(rmse(simulate_mac_relu(X, W, N, rng)[0], P_F))
        times.append(runtime(lambda N=N: simulate_mac_relu(X, W, N, timing_rng)))
        print(f"N = {N:5d}  RMSE {errors[-1]:.4f}  simulation {times[-1]:.4f} s  CAP {cap_time:.4f} s")

    with plt.style.context("default"):          # the paper's figure does not use the style in common.py
        save(plot(errors, times, cap_time), "fig9.png")


def plot(errors, times, cap_time):
    """Fig. 9: RMSE on the left axis and runtimes in seconds on the right axis, versus LENGTHS."""
    fig, left = plt.subplots()
    right = left.twinx()
    lines = [
        *left.plot(LENGTHS, errors, "o-", color="C0", label="Simulation error vs. CAP (RMSE)"),
        *right.plot(LENGTHS, times, "s--", color="C1", label="Simulation runtime (s)"),
        *right.plot(LENGTHS, np.full(len(LENGTHS), cap_time), ":", marker="D", markersize=5, color="C2",
                    linewidth=2, label=f"CAP runtime ({cap_time:.2g} s)")]
    left.set_xscale("log", base=2)
    left.grid(True, which="both", alpha=.3)
    left.set(xlabel="N (bitstream length)", ylabel="RMSE (sim vs copula)",
             title="MAC ReLU: copula vs stochastic simulation")
    right.set_ylabel("Bitstream simulation runtime (s)")
    left.legend(handles=lines, loc="upper center")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
