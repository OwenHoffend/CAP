# CAP specification

Equation numbers refer to the paper. Names in `code` are the ones `tests/test_paper.py` imports;
they are a proposal, so rename them if you like, but change the tests with them.

## Conventions

| Topic | This repository (as in the paper) | sc_sim2 |
|---|---|---|
| Bit order | X1 is the most significant bit, for inputs and outputs | mixed `lsb='left'` and `lsb='right'`, with different defaults |
| MV order | counting order: for n = 3, [1, P3, P2, P23, P1, P13, P12, P123] | by subset size: [1, P1, P2, P3, P12, P13, P23, P123] |
| Q_n | Kronecker power of [[1,1],[0,1]], (24) | same rows, different order |
| A | n* x n: row = RNS, column = SN, columns sum to 1 | transposed: row = SN, column = RNS |
| M_f (PTM) | 2^n x 2^m: row = input pattern, column = output pattern | same shape |

The sc_sim2 results are right within its own ordering. Mixing the two orderings is not.

## The procedure

Inputs: PTM **M_f**, probabilities P_X, and either a target matrix **C_in** or an SNG model
(**s**, **A**). Outputs: P_Z and **C_out**.

**SCC, (3).** `scc(px, py, pxy)`, for scalars or arrays

$$SCC = \begin{cases}\dfrac{P_{XY}-P_XP_Y}{\min(P_X,P_Y)-P_XP_Y} & P_{XY}>P_XP_Y\\[2ex]
\dfrac{P_{XY}-P_XP_Y}{P_XP_Y-\max(P_X+P_Y-1,0)} & \text{otherwise}\end{cases}$$

**(a) SNG model, (12) and (13).** `solve_sng_model(C, refine=True)` returns `(s, A)` or raises `ValueError`.

- Signs: walk each connected component of the graph of nonzero entries, setting
  s_j = s_i sign(C_ij). A contradiction means C is not LD.
- Magnitudes: find A >= 0 with unit column sums such that |C_ij| = sum_k A_ki A_kj for i != j.
  The problem is not convex, so use several random starts.
- What works well: write A as squares divided by their column
  sum, which removes every constraint; use L-BFGS-B with the analytic gradient; solve each
  connected component separately; and increase n* from a lower bound until every SCC is within
  1e-6. The bound is the size of a set of mutually uncorrelated SNs.
- Not in the paper: `refine=True` (the default) then solves |C_ij| = sum_k A_ki A_kj by least squares
  over the nonzero entries of A, which normally brings every SCC within 1e-12.
- A is not unique, and different solutions can give different copulas and different P_Z. Always
  return the model that was used.

**(b) FH copula, (14) to (16).** `FHCopula(s, A)(P)`

$$\mathcal C(P_X)=\sum_\kappa \Big(\prod_j A_{\kappa_j j}\Big)\prod_{i=1}^{n^*}
W\big(M(\{P_j:\kappa_j=i,s_j=1\}),\,M(\{P_j:\kappa_j=i,s_j=-1\})\big)$$

W(a, b) = max(a + b - 1, 0); M is the minimum, and M of an empty set is 1. Skip assignments with
zero weight, and merge assignments that group the SNs the same way.

**(c) Input MV, (19).** `mv_from_copula(copula, P)`: entry q evaluates the copula with P_j where
q_j = 1 and 1 where q_j = 0.

Not in the paper: `mv_by_rns(s, A, P)` gives the same MV without listing the assignments, by adding
one RNS at a time. It costs O(n* 3^n) for any T, so use it when A is dense. `analyze` uses the
paper's method unless called with `mv_method="by_rns"`.

**(d) Transform, (26).** p_out = Q_m M_f^T Q_n^-1 p_in. `mv_to_dv`, `dv_to_mv`,
`ptm_from_function(f, n)`

Never build Q. Reshape the vector to n axes of length 2. For each axis, Q^-1 subtracts the
"bit = 1" half from the "bit = 0" half, and Q adds it (Appendix). This costs n 2^(n-1) operations.
`mv_from_copula`, `mv_to_dv` and `dv_to_mv` also accept one row per sample.

**(e) Outputs.** P_Z and the pairwise probabilities are entries of p_out; (3) gives C_out.
`analyze(ptm, P, C_in=None, model=None, mv_method="copula", groups=None)` returns `P_out`, `C_out`,
`p_out` and `model`. P may have one row per sample. It is the main function, also with partitioning.

`PreparedCircuit(ptm, C_in, model, mv_method, groups)(P)` gives the same result, but does everything that
does not depend on P once, when it is created. Use it when only P changes between calls. It does not help
with sequential circuits, where M_seq depends on P.

## Constant and select inputs

Treat a MUX select or constant input as one more uncorrelated SN, or average it out of the PTM
first, which halves the PTM for each one removed.

## Partitioning (Section IV)

If the output never depends on the joint probability of two groups of inputs, analyze the groups
separately. The groups may overlap. The user supplies the groups; the code does not find them.

- Sobel, (34): six two-input groups replace one 8-input copula. The kernel ignores pixel X5.
- MAC-ReLU: groups {W_i, X_i, R}. R = 0.5 shares its RNS with the X inputs, so SCC(R, X_i) = 1
  and SCC(R, W_i) = 0.
- (35): p_out = Q_m sum_i M_i^T Q_ni^-1 p_in^(i). M_i holds the rows of M_f where all inputs outside group i
  are 0, with the selects averaged out first (not set to 0). p_in^(i) holds the marginals of group i,
  with 0 for those already counted in an earlier group. `group_ptms(f, n, groups, selects=0)` builds
  the M_i by evaluating the circuit on those rows only, never the whole M_f. Pass them to `analyze` as
  `ptm`, with the same `groups`.
- `check_partition(ptm, groups)` raises an error if a circuit does not satisfy Definition 2. It needs
  the PTM of the whole circuit, so use it on small circuits.
- The groups must be valid for every output that is analyzed together. For Sobel, F alone gives 24
  input MV entries (Table V); SCC(W1, W2) needs a separate run on layer 1 top. MAC-ReLU gives 8k.
- (15) applies to primary inputs only. Joint probabilities of internal signals must be computed
  through the circuit, never by calling the copula on internal probabilities.

`cap.circuits` provides `sobel(X)` and `mac_relu(X, W)`, each returning (P_F, SCC at the
correlation-sensitive gate), plus `sobel_target` and `mac_relu_target`. X has one row per sample;
Sobel columns are X1 to X9 in row order. All values are unipolar probabilities, including for the
bipolar MAC, where XNOR multiplies and P_F = max(P_Z, 0.5) is the target. The Sobel SCC is
SCC(W1, W2) only.

## Sequential circuits (Section III-C)

With state-transition matrix T(v_in) and one PTM per state: solve pi = pi T with sum(pi) = 1, then
use M_seq = sum_i pi_i M_f,i, (33). Assumes inputs independent from cycle to cycle.

- `cap.sequential.steady_state(T)` returns pi for any FSM, or raises `ValueError` if pi is not unique.
  `sequential_ptm(pi, ptms)` returns M_seq. Pass it to `analyze` like any other PTM.
- T depends on v_in, so recompute pi and M_seq for every input point.
- Synchronizer of depth d: s = 2d + 1 states, pi_i proportional to (v01/v10)^(i-1). When
  v01 = v10 = 0 the state never moves and pi is undefined, but the outputs equal the inputs in
  every state, so any distribution gives the right answer.
- `cap.sequential.synchronizer_ptm(depth, v_in)` returns M_seq. Output patterns use the same order
  as input patterns. At P_X = P_Y = 0.5 and input SCC -1, the output SCC is (2d-1)/(2d+1).

## Cost

O(2^(n+m) + T n 2^n) without partitioning, where T is the number of assignments with nonzero
weight. T can reach (n*)^n, so keep A sparse.
