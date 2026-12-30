"""Fig. 11: output SCC of the synchronizer versus its input SCC, for depths 1 to 3 at P = 0.5.

(a) CAP, in fig11a.png. (b) Simulation, in fig11b.png. fig11c.png shows both in one plot.

Run from the repository root: python -m experiments.fig11
"""
from matplotlib.colors import to_rgb
import numpy as np

import cap
from cap.sequential import synchronizer_ptm
from experiments import sim
from experiments.common import plt, rmse, save

P, N, DEPTHS = [0.5, 0.5], 2048, (1, 2, 3)


def sng_model(c):
    """The SNG model of two SNs with SCC c."""
    return np.array([1, 1 if c >= 0 else -1]), np.array([[1, abs(c)], [0, 1 - abs(c)]])


def cap_scc(depth, c):
    """Output SCC from CAP. M_seq is rebuilt for every input point."""
    model = sng_model(c)
    v_in = cap.mv_to_dv(cap.mv_from_copula(cap.FHCopula(*model), P))
    return cap.analyze(synchronizer_ptm(depth, v_in), P, model=model).C_out[0, 1]


def main():
    rng = np.random.default_rng(0)
    sccs = np.linspace(-1, 1, 100)
    X, Y = np.stack([sim.sng_model_bitstreams(*sng_model(c), P, N, rng) for c in sccs], axis=1)
    exact, measured = [], []
    for depth in DEPTHS:
        exact.append(np.array([cap_scc(depth, c) for c in sccs]))
        measured.append(sim.measured_scc(*sim.synchronizer(X, Y, depth)))
        print(f"depth {depth}: output SCC {exact[-1][0]:.3f} at input SCC -1, "
              f"RMSE of the simulation relative to CAP {rmse(measured[-1], exact[-1]):.4f}")
    with plt.style.context("default"):          # the paper's figure does not use the style in common.py
        save(plot("plot", sccs, sccs, exact), "fig11a.png")
        save(plot("scatter", sccs, sim.measured_scc(X, Y), measured), "fig11b.png")
        save(plot_merged(sccs, exact, measured), "fig11c.png")


def plot(kind, sccs, input_sccs, output_sccs):
    """One half of Fig. 11. kind: "plot" for lines or "scatter" for points. output_sccs: one per depth."""
    fig, ax = plt.subplots()
    draw = getattr(ax, kind)
    draw(sccs, input_sccs, label="Input SCC")
    for depth, output in zip(DEPTHS, output_sccs, strict=True):
        draw(sccs, output, label=f"Output SCC depth={depth}")
    ax.set(title="Input SCC vs Output SCC", xlabel="Test SCC", ylabel="Output SCC")
    ax.legend()
    return fig


def plot_merged(sccs, exact, measured):
    """Both halves of Fig. 11 in one plot. exact, measured: the output SCCs from CAP and simulation, by depth."""
    fig, ax = plt.subplots()
    ax.plot(sccs, sccs, label="Input SCC")
    for i, depth in enumerate(DEPTHS):
        ax.plot(sccs, measured[i], color=lighter(f"C{i + 1}"), zorder=2)
        ax.plot(sccs, exact[i], color=f"C{i + 1}", label=f"Output SCC depth={depth} (CAP)", zorder=3)
    ax.plot([], [], color=lighter("black"), label=f"Simulation, N={N} (lighter lines)")     # only for the legend
    ax.set(title="Input SCC vs Output SCC", xlabel="Input SCC", ylabel="Output SCC")
    ax.legend(loc="lower right")
    return fig


def lighter(color):
    """The color mixed with white."""
    return 1 - .45 * (1 - np.array(to_rgb(color)))


if __name__ == "__main__":
    main()
