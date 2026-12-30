"""Data, timing and plot settings shared by the experiment scripts."""
from pathlib import Path
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt     # noqa: E402  (after the backend is set)

RESULTS = Path(__file__).parents[1] / "results"
IMAGE = Path(__file__).parent / "data" / "cameraman.npy"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"     # in this order
INK, GRAY = "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 200, "figure.constrained_layout.use": True, "font.size": 8, "text.color": INK,
    "axes.labelcolor": GRAY, "axes.edgecolor": "#c2c2c2", "axes.titlesize": 8, "axes.grid": True,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#e7e7e7", "grid.linewidth": .5, "xtick.color": GRAY, "ytick.color": GRAY,
    "lines.linewidth": 1.5, "legend.frameon": False, "legend.labelcolor": GRAY})


def save(fig, name):
    """Write a figure to results/, which is not committed."""
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / name)
    plt.close(fig)
    print("wrote", RESULTS / name)


def image_windows():
    """The 254 x 254 = 64,516 windows of 3 x 3 pixels of the test image, one per row."""
    image = np.load(IMAGE)
    return np.lib.stride_tricks.sliding_window_view(image, (3, 3)).reshape(-1, 9)


def rmse(a, b):
    return np.sqrt(np.mean((a - b)**2))


def runtime(run, num_repeat_runs=5):
    """Seconds that one call of run() takes. Used for every runtime in Table IV and Fig. 9."""

    avg = 0
    for _ in range(num_repeat_runs):
        start = time.perf_counter()
        run()
        avg += time.perf_counter() - start
    return avg / num_repeat_runs
