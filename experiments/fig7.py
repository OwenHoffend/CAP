"""Fig. 7(c) to (e): the Sobel result on the test image: correct, simulated and from CAP.

Run from the repository root: python -m experiments.fig7
"""
import numpy as np

from cap import circuits
from experiments.case_studies import simulate_sobel
from experiments.common import image_windows, plt, save

N = 512


def main():
    X = image_windows()
    print(X.dtype)
    images = {"(c) Correct": circuits.sobel_target(X),
              f"(d) Simulation, N = {N}": simulate_sobel(X, N, np.random.default_rng(0))[0],
              "(e) CAP": circuits.sobel(X)[0]}
    top = max(image.max() for image in images.values())             # one gray scale for all three
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
    for ax, (title, image) in zip(axes, images.items(), strict=True):
        ax.imshow(image.reshape(254, 254), cmap="gray", vmin=0, vmax=top)
        ax.set_title(title)
        ax.axis("off")
    save(fig, "fig7.png")


if __name__ == "__main__":
    main()
