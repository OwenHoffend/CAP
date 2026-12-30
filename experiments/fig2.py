"""Fig. 2(b), (c): the two-gate XOR-AND circuit with three maximally correlated inputs.

Run from the repository root: python -m experiments.fig2
"""
import numpy as np

import cap
from experiments import sim
from experiments.common import plt, rmse, save

P1, P2, W_BITS = 0.75, 0.25, 8


def circuit(x1, x2, x3):
    """Y1, Y2 and Z of Fig. 2(a)."""
    y1 = x1 ^ x2
    return y1, x3, y1 & x3


def main():
    p3 = np.linspace(0, 1, 1000)
    P = np.column_stack([np.full_like(p3, P1), np.full_like(p3, P2), p3])
    r = cap.analyze(cap.ptm_from_function(circuit, 3), P, model=(np.ones(3), np.ones((1, 3))))
    rng = np.random.default_rng(0)
    measured = {N: sim.simulate(circuit, P, [0, 0, 0], N, W_BITS, 0, rng) for N in (128, 256)}
    for N, P_out in measured.items():
        print(f"N = {N}: RMSE of the simulation relative to CAP {rmse(P_out[:, 2], r.P_out[:, 2]):.4f}")
    scc = r.C_out[:, 0, 1]
    print(f"SCC(Y1, Y2) ranges from {np.nanmin(scc):.3f} to {np.nanmax(scc):.3f}")
    with plt.style.context("default"):          # the paper's figure does not use the style in common.py
        save(plot(p3, scc, r.P_out[:, 2], measured[128]), "fig2.png")


def plot(p3, scc, P_Z, measured):
    """The two plots of Fig. 2. measured: P_Y1, P_Y2 and P_Z from simulation, one row per point of p3."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6.2))
    simulated_scc = cap.scc(*measured.T)        # Z = Y1 AND Y2, so P_Z is their joint probability
    left.plot(p3, simulated_scc, label="Simulation (N=128)", color="orange", linewidth=2)
    left.plot(p3, scc, label="CAP Analysis", color="blue", linewidth=2)
    left.set_ylabel("$SCC(Y_1, Y_2)$", fontsize=22)
    left.set_title("$SCC(Y_1, Y_2)$ vs. $P_{X_3}$", fontsize=22)

    difference = abs(P1 - P2)
    right.plot(p3, measured[:, 2], label="Simulation (N=128)", color="orange", linewidth=2)
    right.plot(p3, np.minimum(difference, p3), label="$min(|P_{X_1}-P_{X_2}|, P_{X_3})$", color="red",
               linewidth=2)
    right.plot(p3, difference * p3, label="$|P_{X_1}-P_{X_2}|P_{X_3}$", color="green", linewidth=2)
    right.plot(p3, P_Z, label="CAP Analysis", color="blue", linewidth=2)
    right.set_ylabel("$P_{Z}$", fontsize=22)
    right.set_title("$P_{Z}$ vs. $P_{X_3}$", fontsize=22)

    for ax in (left, right):
        ax.set_xlabel("$P_{X_3}$", fontsize=22)
        ax.tick_params(axis="both", labelsize=18)
        ax.legend(fontsize=17, loc="lower right", borderpad=.25, labelspacing=.25, handlelength=1.4,
                  handletextpad=.4)
    fig.tight_layout(pad=.6)
    return fig


if __name__ == "__main__":
    main()
