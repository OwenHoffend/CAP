"""Table IV: CAP versus bit-level simulation: average SCC, RMSE between the two, and runtime.

The SCC is that of the correlation-sensitive gate: SCC(W1, W2) for Sobel, SCC(Z, R) for MAC-ReLU, and the
output SCC for the synchronizer. pz_rmse and scc_rmse compare simulation with CAP, sample by sample. A sample has
no SCC if a simulated bitstream is constant; such samples are left out of all three SCC columns and counted
below the table.

The CAP runtime leaves out the setup, which happens once per circuit, whatever the number of samples:
building the group PTMs and preparing the analysis. That time is printed below the table.

The synchronizer rows use uncorrelated inputs and ideal RNSs. Their P_Z is P(X' = Y' = 1), the output of an AND
gate after the synchronizer.

Writes results/table4.csv, and the printed table to results/table4.txt.

Run from the repository root: python -m experiments.table4
The defaults are N = 512 and 6-bit SNGs. Other settings get their own files, such as table4_N2048_w8.txt:
python -m experiments.table4 --N 2048 --w 8
"""
import argparse
import csv
from functools import partial

import numpy as np

from cap import circuits
from experiments.case_studies import (W_BITS, prepare_synchronizer, simulate_mac_relu, simulate_sobel,
                                      simulate_synchronizer)
from experiments.common import RESULTS, image_windows, rmse, runtime

N, SAMPLES, K, DEPTHS = 512, 500, 128, (1, 2, 3)      # N is the default
REPEATS = 20        # every runtime is the mean of this many runs
HEADER = ("circuit", "dataset", "sim_avg_scc", "cap_avg_scc", "scc_rmse", "pz_rmse",
          "sim_runtime_s", "cap_runtime_s", "speedup")
FORMATS = "", "", ".3f", ".3f", ".4f", ".4f", ".4f", ".5f", ".1f"


def row(circuit, dataset, args, simulate, analyze, rng, N):
    """One row of the table, and its number of samples without a simulated SCC. args: the input arrays."""
    P_cap, scc_cap = analyze(*args)
    P_sim, scc_sim = simulate(*args, N, rng)
    valid = ~np.isnan(scc_sim)
    timing_rng = np.random.default_rng(1)       # so that the number of repeats changes no data
    sim_time = runtime(lambda: simulate(*args, N, timing_rng), REPEATS)
    cap_time = runtime(lambda: analyze(*args), REPEATS)
    return (circuit, dataset, scc_sim[valid].mean(), scc_cap[valid].mean(), rmse(scc_sim[valid], scc_cap[valid]),
            rmse(P_sim, P_cap), sim_time, cap_time, sim_time / cap_time), np.sum(~valid)


def ascii_table(rows):
    """The table as text, with a border around every column. Numbers are aligned to the right."""
    cells = [HEADER, *([format(value, f) for value, f in zip(r, FORMATS, strict=True)] for r in rows)]
    widths = [max(map(len, column)) for column in zip(*cells)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = ["| " + " | ".join(cell.ljust(width) if j < 2 else cell.rjust(width)
                               for j, (cell, width) in enumerate(zip(r, widths))) + " |" for r in cells]
    return "\n".join([border, lines[0], border, *lines[1:], border])


def main(N=N, w=W_BITS):
    rng = np.random.default_rng(0)
    sobel = partial(simulate_sobel, w=w), circuits.sobel
    mac = partial(simulate_mac_relu, w=w), circuits.mac_relu
    size = SAMPLES, K
    rows = [row("Sobel", "Cameraman", (image_windows(),), *sobel, rng, N),
            row("Sobel", "Uniform", (rng.random((SAMPLES, 9)),), *sobel, rng, N),
            row("MAC-ReLU", "Beta(3.5,1)", (rng.beta(3.5, 1, size), rng.beta(3.5, 1, size)), *mac, rng, N),
            row("MAC-ReLU", "Uniform", (rng.random(size), rng.random(size)), *mac, rng, N)]
    P = rng.random((SAMPLES, 2))
    for depth in DEPTHS:
        rows.append(row(f"Sync. d={depth}", "Uniform", (P,),
                        lambda P, N, rng, depth=depth: simulate_synchronizer(P, depth, N, rng),
                        prepare_synchronizer(depth), rng, N))
    rows, without_scc = zip(*rows)
    sobel_setup = runtime(circuits.prepare_sobel, REPEATS)
    mac_setup = runtime(lambda: circuits.prepare_mac_relu(K), REPEATS)
    sync_setup = runtime(lambda: prepare_synchronizer(DEPTHS[-1]), REPEATS)
    text = (f"Table IV: CAP versus bit-level simulation at N = {N}\n\n{ascii_table(rows)}\n\n"
            f"Sobel and MAC-ReLU: one LFSR gives all RNSs ({w} bits each) and MUX selects (1 bit each).\n"
            f"  Sobel: 1 RNS and 3 selects. MAC-ReLU: 2 RNSs and {K.bit_length() - 1} selects.\n"
            "Sync.: ideal RNSs, which are independent in every cycle and not rounded.\n\n"
            f"Samples without a simulated SCC, by row: {', '.join(map(str, without_scc))}\n\n"
            f"Runtimes are means of {REPEATS} runs.\n"
            "CAP setup including the PTMs, once per circuit, not in cap_runtime_s:\n"
            f"  Sobel               {sobel_setup:.5f} s\n  MAC-ReLU (k = {K})  {mac_setup:.5f} s\n"
            f"  Sync. (d = {DEPTHS[-1]})       {sync_setup:.5f} s\n")
    print(text)
    RESULTS.mkdir(exist_ok=True)
    name = "table4" if (N, w) == (512, W_BITS) else f"table4_N{N}_w{w}"
    (RESULTS / f"{name}.txt").write_text(text, encoding="ascii")
    with open(RESULTS / f"{name}.csv", "w", newline="") as file:
        csv.writer(file).writerows([HEADER, *rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Table IV: CAP versus bit-level simulation")
    parser.add_argument("--N", type=int, default=N, help="bitstream length")
    parser.add_argument("--w", type=int, default=W_BITS, help="bits per RNS")
    main(**vars(parser.parse_args()))
