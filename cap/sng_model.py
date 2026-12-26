"""Finding an SNG model (s, A) for a target SCC matrix, block (a) of CAP, Section II-B."""
import numpy as np
from scipy.optimize import least_squares, minimize

TRIANGULAR_STARTS = 10      # tried first: SN j uses only the first j RNSs, as in Fig. 5
GENERAL_STARTS = 30
PATIENCE = 3                # give up after this many extra RNSs that do not reduce the error
DROP_THRESHOLDS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
REFINED_TOL = 1e-12         # SCC error that the refinement aims for
ROUNDING = 1e-14            # refined entries of A below this are set to 0


def solve_sng_model(C, tol=1e-6, rng=None, refine=True):
    """Find an SNG model (s, A) whose SCC matrix (12) matches C, by solving (13).

    C: n x n target SCC matrix. tol: largest error allowed in any SCC; entries of C within tol
    of 0 count as 0. rng: numpy Generator for the random starts, by default a fixed seed, so
    repeated calls return the same model.

    refine: after a model within tol is found, reduce its SCC error further, normally below 1e-12.
    This step is not in the paper; refine=False leaves it out. It does not affect which matrices
    are accepted. With SCCs very close to 1 or -1 (such as 0.9999) the error can stay above 1e-12,
    but it is never larger than without the refinement.

    Returns s (n signs) and A (n* x n: row = RNS, column = SN). A is not unique: other models can
    match C and give different output probabilities, so keep the one that was used.

    Raises ValueError if C is not a valid SCC matrix, or if no model is found. Contradicting signs
    and a |C| that is not positive semidefinite prove that C is not linearly decomposable (LD).
    Otherwise the search failed, which makes it very likely but is not a proof.
    """
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol}")
    C = _check_scc_matrix(C, tol)
    C = np.where(np.abs(C) <= tol, 0, C)
    rng = np.random.default_rng(0) if rng is None else rng
    s, components = _signs_and_components(C)

    # SNs in different components are uncorrelated and cannot share an RNS, so each component is
    # solved separately and gets its own RNSs.
    blocks = [_solve_component(np.abs(C[np.ix_(c, c)]), c, tol, rng, refine) for c in components]
    A = np.zeros((sum(len(block) for block in blocks), len(C)))
    row = 0
    for component, block in zip(components, blocks):
        A[row:row + len(block), component] = block
        row += len(block)
    return s, A[sorted(range(len(A)), key=lambda k: tuple(-A[k]))]      # X1's main RNS first


def _check_scc_matrix(C, tol):
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or C.size == 0:
        raise ValueError(f"C must be a square matrix, got shape {C.shape}")
    if not (np.abs(C) <= 1 + tol).all():
        raise ValueError("C has an entry outside [-1, 1]")
    if np.abs(C - C.T).max() > tol:
        raise ValueError("C is not symmetric")
    if np.abs(np.diag(C) - 1).max() > tol:
        raise ValueError("the diagonal of C must be 1")
    return (C + C.T) / 2


def _signs_and_components(C):
    """Set s_j = s_i sign(C_ij) along the nonzero entries of C, one component at a time."""
    n = len(C)
    s, components = np.zeros(n), []
    for root in range(n):
        if s[root] != 0:
            continue
        s[root] = 1
        component, stack = [root], [root]
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(C[i]).tolist():
                sign = s[i] * np.sign(C[i, j])
                if s[j] == 0:
                    s[j] = sign
                    component.append(j)
                    stack.append(j)
                elif s[j] != sign:
                    raise ValueError(f"C is not LD: the signs of its entries contradict each "
                                     f"other (found at X{i + 1}, X{j + 1})")
        components.append(sorted(component))
    return s, components


def _solve_component(C_abs, component, tol, rng, refine):
    """Magnitudes A for one component, trying n* upward from a lower bound.

    C_abs holds |C_ij|, which equals the target s_i s_j C_ij of (13) because s_i s_j = sign(C_ij).
    """
    n = len(C_abs)
    names = ", ".join(f"X{j + 1}" for j in component)
    # |C| = A^T A + a diagonal matrix with entries 1 - sum_k A_kj^2 >= 0, so it must be PSD.
    if np.linalg.eigvalsh(C_abs)[0] < -n * tol:
        raise ValueError(f"C is not LD: its magnitudes are not positive semidefinite for {names}")
    best_error, stalled = np.inf, 0
    for n_star in range(_min_rns(C_abs), n * (n + 1) // 2 + 1):
        previous = best_error
        for start in range(TRIANGULAR_STARTS + GENERAL_STARTS):
            A = _local_solve(C_abs, n_star, rng, triangular=start < TRIANGULAR_STARTS)
            error = _max_error(A, C_abs)
            if error <= tol:
                return _refined(A, C_abs, tol) if refine else _drop_tiny_entries(A, C_abs, tol)
            best_error = min(best_error, error)
            if n_star == 1:                 # A is all ones, so there is nothing else to try
                break
        stalled = stalled + 1 if best_error > 0.99 * previous else 0
        if stalled >= PATIENCE:
            break
    raise ValueError(f"no SNG model found for {names}: the closest has an SCC error of "
                     f"{best_error:.2g} (tol = {tol:g}), so C is probably not LD")


def _min_rns(C_abs):
    """Lower bound on n*: the size of a (greedily chosen) set of mutually uncorrelated SNs."""
    chosen = []
    for i in np.argsort(np.count_nonzero(C_abs, axis=1), kind="stable"):
        if not C_abs[i, chosen].any():
            chosen.append(i)
    return len(chosen)


def _local_solve(C_abs, n_star, rng, triangular):
    """One local solve of (13) from a random start.

    A = X^2 / (column sums of X^2) is nonnegative with unit column sums for any X, so the problem
    has no constraints.
    """
    shape = (n_star, len(C_abs))

    def objective(x):
        X = x.reshape(shape)
        total = np.sum(X**2, axis=0)
        A = X**2 / total
        E = A.T @ A - C_abs
        np.fill_diagonal(E, 0)
        G = 2 * A @ E                                               # gradient in A
        gradient = 2 * X / total * (G - np.sum(G * A, axis=0))      # chain rule to X
        return 0.5 * np.sum(E**2), gradient.ravel()

    X = rng.random(shape) + 0.02
    if triangular:
        X = np.triu(X)      # an entry that starts at 0 has zero gradient and stays 0
    x = minimize(objective, X.ravel(), jac=True, method="L-BFGS-B",
                 options={"maxiter": 5000, "maxfun": 6000, "ftol": 1e-18, "gtol": 1e-9}).x
    A = x.reshape(shape)**2
    return A / A.sum(axis=0)


def _max_error(A, C_abs):
    E = A.T @ A - C_abs
    np.fill_diagonal(E, 0)
    return np.abs(E).max()


def _drop_tiny_entries(A, C_abs, tol):
    """Set negligible weights to exactly 0 where C still matches, so they add no copula terms."""
    return next(_sparser_versions(A, C_abs, tol))


def _sparser_versions(A, C_abs, tol):
    """A with its small entries set to 0, sparsest first, where C still matches; then A itself."""
    for threshold in DROP_THRESHOLDS:
        B = np.where(A < threshold, 0, A)
        B /= B.sum(axis=0)
        if _max_error(B, C_abs) <= tol:
            yield B
    yield A


def _refined(A, C_abs, tol):
    """Reduce the SCC error of A, starting from its sparsest version. Not in the paper.

    If a version does not reach REFINED_TOL, an entry that was set to 0 may be needed, so try the
    next version, which has fewer zeros. If none does, keep the sparsest one.
    """
    sparsest = None
    for B in _sparser_versions(A, C_abs, tol):
        B = min(B, _least_squares(B, C_abs), key=lambda version: _max_error(version, C_abs))
        if _max_error(B, C_abs) <= REFINED_TOL:
            return B
        if sparsest is None:
            sparsest = B
    return sparsest


def _least_squares(A, C_abs):
    """Solve A^T A = |C| for i < j from the start A, changing only its nonzero entries."""
    nonzero, pairs = A > 0, np.triu_indices(len(C_abs), 1)
    if pairs[0].size == 0:
        return A

    def to_A(x):                            # unit column sums for any x, as in _local_solve
        X = np.zeros(A.shape)
        X[nonzero] = x**2
        return X / X.sum(axis=0)

    def residuals(x):
        B = to_A(x)
        return (B.T @ B - C_abs)[pairs]

    x = least_squares(residuals, np.sqrt(A[nonzero]), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
    A = to_A(x)
    A[A < ROUNDING] = 0
    return A / A.sum(axis=0)
