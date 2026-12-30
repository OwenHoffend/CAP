"""Fig. 6: SCCs produced by the MUX-based SNG of Fig. 5 for 1000 random input triplets, N = 2048.

The SNG is simulated as Section II-B describes it, with s = [1, -1, 1], so X2 uses complemented RNSs.
Run from the repository root: python -m experiments.fig6
"""
import numpy as np

from experiments import sim
from experiments.common import plt, save

S = np.array([1, -1, 1])
A = np.array([[1, .4, .3], [0, .6, .3], [0, 0, .4]])
TRIPLETS, N = 1000, 2048
PAIRS = (0, 1), (0, 2), (1, 2)


def main():
    rng = np.random.default_rng(0)
    X = sim.sng_model_bitstreams(S, A, rng.random((TRIPLETS, 3)), N, rng)
    sccs = []
    for i, j in PAIRS:
        scc = sim.measured_scc(X[i], X[j])
        constant = np.isnan(scc)                    # a bitstream of all 0s or all 1s has no SCC
        sccs.append(scc[~constant])
        print(f"SCC(X{i + 1}, X{j + 1}): target {S[i] * S[j] * A[:, i] @ A[:, j]:.1f}, mean {sccs[-1].mean():.3f}, "
              f"s.d. {sccs[-1].std():.3f}, {constant.sum()} triplets without an SCC")
    with plt.style.context("default"):          # the paper's figure does not use the style in common.py
        save(plot(sccs), "fig6.png")


def plot(sccs):
    """The three histograms of Fig. 6. sccs: the measured SCCs of each pair in PAIRS."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, scc, (i, j), color in zip(axes, sccs, PAIRS, ("blue", "green", "red"), strict=True):
        ax.hist(scc, bins=30, color=color, alpha=.7)
        ax.set_title(f"Histogram of SCC(X{i + 1}, X{j + 1})\nmean={scc.mean():.3f}, std={scc.std():.3f}")
        ax.set(xlabel="Correlation", ylabel="Frequency")
        ax.axvline(scc.mean(), color="black", linestyle="dashed", linewidth=1)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    main()
