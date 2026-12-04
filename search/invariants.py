"""Graph invariant engine for the Duhamel-Cazenave conjecture language.

Computes every invariant used by the open conjectures:
  global : n, m, rank(A), rank(L), lambda1, lambda2 (adjacency), mu1, mu2 (Laplacian),
           tr(A) (= 0), tr(L) (= 2m), Randic index R, radius, diameter
  vertex : degree, temp = deg / (n - deg)                       (for max-v)
  edge   : deg(u), deg(v) over directed edges (both orientations) (for max-v-u)
Matrices: adjacency A, Laplacian L = D - A, distance matrix (BFS).

Conventions follow the authors' evaluator (prouveur/graphs.py, prouveur/evalnum.py):
  * eigenvalues counted with multiplicity, lambda2 = second largest (needs n >= 2);
  * rank = number of eigenvalues with |x| > 1e-8 (identical to numpy matrix_rank(tol=1e-8)
    for symmetric matrices, whose singular values are the |eigenvalues|);
  * edge arrays hold both orientations (u, v) and (v, u), padded with NaN to a common length.

Two APIs:
  invariants_batch(A)  A: (N, n, n) 0/1 array of N graphs with the same n -> dict of arrays
  invariants(A)        A: (n, n) single graph -> dict of Python scalars / 1-D arrays
"""
import numpy as np

RANK_TOL = 1e-8

GLOBAL_KEYS = ('n', 'm', 'rA', 'rL', 'l1', 'l2', 'mu1', 'mu2', 'sA', 'sL', 'R', 'rad', 'dia')


def adjacency_from_edges(n, edges):
    """Dense 0/1 adjacency matrix (uint8) from an edge list."""
    A = np.zeros((n, n), dtype=np.uint8)
    for a, b in edges:
        if a == b:
            raise ValueError('loops are not allowed')
        A[a, b] = A[b, a] = 1
    return A


def laplacian_batch(A):
    """Laplacian L = D - A for a stack of adjacency matrices (float64)."""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[-1]
    L = -A
    idx = np.arange(n)
    L[..., idx, idx] = A.sum(axis=-1)
    return L


def distance_matrix_batch(A):
    """All-pairs shortest-path distances for a stack (N, n, n); inf when unreachable."""
    A = np.asarray(A)
    N, n, _ = A.shape
    Af = A.astype(np.float32)
    D = np.full((N, n, n), np.inf)
    eye = np.eye(n, dtype=bool)
    D[:, eye] = 0.0
    reach = np.broadcast_to(eye, (N, n, n)).copy()
    for k in range(1, n):
        nxt = (reach.astype(np.float32) @ Af) > 0
        new = nxt & ~reach
        if not new.any():
            break
        D[new] = k
        reach |= new
    return D


def edge_degree_arrays(A, deg):
    """Directed-edge degree arrays du, dv of shape (N, E), NaN-padded (E = max 2m in batch).

    For every directed edge (s, t) with A[s, t] = 1: du = deg(t), dv = deg(s)
    (same orientation convention as the authors; both orientations are present anyway).
    """
    N = A.shape[0]
    g, s, t = np.nonzero(A)
    counts = np.bincount(g, minlength=N)
    E = int(counts.max()) if N else 0
    du = np.full((N, max(E, 1)), np.nan)
    dv = np.full((N, max(E, 1)), np.nan)
    if len(g):
        start = np.cumsum(counts) - counts
        pos = np.arange(len(g)) - start[g]
        du[g, pos] = deg[g, t]
        dv[g, pos] = deg[g, s]
    return du, dv


SNAP_TOL = 1e-9


def snap_integers(x, tol=SNAP_TOL):
    """Replace values within tol of an integer by that integer.

    Graph eigenvalues are algebraic integers; integer eigenvalues (0, -1, 1, 2, n, ...) are very
    common and eigvalsh returns them with ~1e-15 noise. Without snapping, exact degeneracies such
    as 1 + lambda2 = 0 or rank(A) - lambda2 = 0 become +-1e-15 and log/power/division give
    noise-dependent results (this caused 2 missed counterexamples in validation). A non-integer
    eigenvalue of a small graph lying within 1e-9 of an integer is not expected; in any case
    every hit is re-checked at 60 digits.
    """
    r = np.round(x)
    return np.where(np.abs(x - r) < tol, r, x)


def randic_from_edges(du, dv):
    """Randic index sum_{uv in E} 1/sqrt(deg u * deg v), grouped by the integer product p:
    R = sum_p c_p / sqrt(p). One rounding per distinct p, so R(K4) = 2 and R(d-regular) = n/2
    come out exactly."""
    N = du.shape[0]
    p = du * dv
    ok = ~np.isnan(p)
    if not ok.any():
        return np.zeros(N)
    P = np.where(ok, p, 0).astype(np.int64)
    pmax = int(P.max())
    g = np.broadcast_to(np.arange(N)[:, None], P.shape)[ok]
    counts = np.bincount(g * (pmax + 1) + P[ok], minlength=N * (pmax + 1)).reshape(N, pmax + 1)
    # c_p / sqrt(p): a division, so 6 / sqrt(9) = 2 and m / sqrt(d^2) = n/2 are exact
    return (counts[:, 1:] / 2 / np.sqrt(np.arange(1, pmax + 1))).sum(axis=1)


def invariants_batch(A, edges=True, keep_spectra=False):
    """All invariants for a stack of same-size graphs. A: (N, n, n) 0/1 array.

    Returns a dict; global invariants are arrays of shape (N,), 'deg' is (N, n),
    'du'/'dv' are (N, E). 'connected' is a boolean (N,) array.
    """
    A = np.asarray(A)
    if A.ndim == 2:
        A = A[None]
    N, n, _ = A.shape
    Af = A.astype(np.float64)
    deg = Af.sum(axis=2)
    m = deg.sum(axis=1) / 2
    L = laplacian_batch(Af)
    ea = snap_integers(np.linalg.eigvalsh(Af))          # ascending
    el = snap_integers(np.linalg.eigvalsh(L))
    nan = np.full(N, np.nan)
    D = distance_matrix_batch(A)
    ecc = D.max(axis=2)
    du, dv = edge_degree_arrays(A, deg)
    R = randic_from_edges(du, dv)
    out = dict(
        n=np.full(N, float(n)),
        m=m,
        deg=deg,
        rA=(np.abs(ea) > RANK_TOL).sum(axis=1).astype(float),
        rL=(np.abs(el) > RANK_TOL).sum(axis=1).astype(float),
        l1=ea[:, -1],
        l2=ea[:, -2] if n >= 2 else nan,
        mu1=el[:, -1],
        mu2=el[:, -2] if n >= 2 else nan,
        sA=np.zeros(N),                 # trace of A, exactly 0 (no loops)
        sL=2 * m,                       # trace of L = sum of degrees
        R=R,
        rad=ecc.min(axis=1),
        dia=ecc.max(axis=1),
        connected=np.isfinite(ecc).all(axis=1),
        Delta=deg.max(axis=1),
        delta=deg.min(axis=1),
    )
    if edges:
        out['du'], out['dv'] = du, dv
    if keep_spectra:
        out['eigA'], out['eigL'], out['dist'] = ea, el, D
    return out


def invariants(A, keep_spectra=True):
    """Invariants of a single graph (A: (n, n)); scalars as Python floats."""
    b = invariants_batch(np.asarray(A)[None], edges=True, keep_spectra=keep_spectra)
    out = {}
    for k, v in b.items():
        if k in ('deg', 'eigA', 'eigL', 'dist'):
            out[k] = v[0]
        elif k in ('du', 'dv'):
            out[k] = v[0][~np.isnan(v[0])]
        else:
            out[k] = v[0].item()
    return out


def subbatch(b, mask):
    """Restrict a batch-invariant dict to the graphs selected by a boolean mask or index array."""
    return {k: v[mask] for k, v in b.items()}
