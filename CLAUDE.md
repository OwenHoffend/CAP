# CAP: correlation analysis for stochastic computing

Standalone Python implementation of the CAP framework from the paper "General Analysis of
Correlation in Stochastic Computing" (Owen Hoffend, target: IEEE TCAD). The paper points
readers to this repository, so its main job is to reproduce the paper's results correctly.

@docs/CAP_SPEC.md

- `../sc_sim2`: the old repository. Read only: never edit, move or commit anything there.
- `private/`: ignored by git, never commit it or quote it in committed files.
  - `private/MIGRATION.md`: what to take from sc_sim2, known bugs, build stages and open
    decisions. Read it before moving any code.
  - `private/paper.md`: the current draft, for exact wording and equations.
  - `private/PTV_new_solver.py`: sc_sim2's `CAP/PTV.py` with a tested replacement for the SNG
    model solver. Source material for stage 2.

## Commands

- Install: `pip install -e ".[dev]"`
- All tests: `pytest -q`
- One stage: `pytest -q -k Stage1`

## Rules

- `tests/test_paper.py` encodes the paper. If the code and a test disagree, assume the code is
  wrong. Never change an expected value or tolerance without asking Owen.
- The paper's conventions win over sc_sim2's. They differ in bit order and in the orientation of
  A; see the table in the spec.
- One bit order everywhere. No `lsb=` parameters.
- Port behaviour, not files. Rewrite each function cleanly, then compare it with sc_sim2.
- The core (`cap/`) depends only on NumPy and SciPy. Plotting, SymPy and pylfsr stay in
  `experiments/` or optional extras. The core never imports the simulator.
- No silent fallbacks. If an input is outside the model, raise an error that says why.
- Computation returns values and never prints or plots. Randomness comes from a seeded
  `numpy.random.Generator` passed in by the caller.
- Reference the equation or section a function implements in its docstring.
- Never edit the paper's figure images. Owen keeps them in a separate figure repository.
  Experiment scripts write new plots to `results/`, which is not committed.
- If a rerun changes a number printed in the paper, report old and new values to Owen.
  Do not quietly adjust the script to match.

## Wording

Use the paper's terms in names, docs and the README.

- Say "SNG model (s, A)", not "RNS model". Write P_X, never B_X.
- Vectors and matrices are bold italic in math; scalars are italic.
- MV = marginal vector, DV = distribution vector, FH = Fréchet-Hoeffding, LD = linearly
  decomposable, CI = correlation insensitive.
- Partitioning is something CAP uses, not a claimed contribution. Reference [16] (Alaghi and
  Hayes, 2015) covers finding CI sets only; Definition 2 (partitioning) is Owen's own method.
