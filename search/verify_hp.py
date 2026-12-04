"""High-precision (mpmath, 60 digits) re-evaluation of a conjecture on one graph.

Used to confirm that a float64 hit is a genuine violation and not rounding noise.
Exact parts: degrees, m, n, rank (fraction-free Bareiss elimination on integers), radius, diameter.
Eigenvalues: mpmath.eigsy at 60 digits.

Zero recognition: every eigenvalue and every intermediate result with |x| < 1e-40 is treated as
exactly 0. At 60 digits the rounding noise is ~1e-58, while a genuinely non-zero value of these
expressions on small graphs is astronomically larger than 1e-40. This turns exact degeneracies
(lambda2 = 0, 1 + lambda2 = 0, R - 2 = 0, ...) into exact zeros, so x/0, log 0, 0^0 get their
mathematical meaning instead of a noise-dependent huge value.

Usage:  python -I verify_hp.py <conjecture id> <graph6>
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # needed under python -I
import numpy as np
import mpmath as mp


import conjectures as C
import graphgen
import invariants as I

mp.mp.dps = 60
ZERO = mp.mpf('1e-40')


class Undefined(Exception):
    pass


def _z(x):
    """Zero recognition (see module docstring)."""
    return mp.mpf(0) if (mp.isfinite(x) and abs(x) < ZERO) else x


def exact_rank(M):
    """Exact rank of an integer matrix by fraction-free (Bareiss) elimination on Python ints."""
    M = [[int(x) for x in row] for row in M]
    rows, cols = len(M), len(M[0]) if M else 0
    r, prev = 0, 1
    for c in range(cols):
        p = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        for i in range(r + 1, rows):
            for j in range(c + 1, cols):
                M[i][j] = (M[i][j] * M[r][c] - M[i][c] * M[r][j]) // prev
            M[i][c] = 0
        prev = M[r][c]
        r += 1
        if r == rows:
            break
    return r


def _eigsy(M):
    """Eigenvalues of a symmetric integer matrix with mpmath. Its QL iteration allows 2*dps steps per
    eigenvalue, which graphs with very large twin classes (hundreds of equal eigenvalues) can
    exceed; then retry at 3x and 8x the working precision and round back to the current one."""
    for f in (1, 3, 8):
        try:
            with mp.workdps(mp.mp.dps * f):
                E = mp.eigsy(mp.matrix(M), eigvals_only=True)
            return [+E[i] for i in range(len(M))]
        except RuntimeError:
            if f == 8:
                raise


def hp_invariants(A):
    A = np.asarray(A, dtype=int)
    n = A.shape[0]
    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    EA = _eigsy(A.tolist())
    EL = _eigsy(L.tolist())
    eA = sorted(_z(EA[i]) for i in range(n))
    eL = sorted(_z(EL[i]) for i in range(n))
    D = I.distance_matrix_batch(A[None].astype(np.uint8))[0]
    if not np.isfinite(D).all():
        raise Undefined('graph is disconnected')
    ecc = D.max(axis=1)
    R = mp.fsum(1 / mp.sqrt(int(deg[i]) * int(deg[j])) for i in range(n) for j in range(i + 1, n) if A[i, j])
    return dict(
        n=n, deg=[int(d) for d in deg], A=A,
        rA=exact_rank(A.tolist()), rL=exact_rank(L.tolist()),
        l1=eA[-1], l2=eA[-2], mu1=eL[-1], mu2=eL[-2], sA=mp.mpf(0), sL=mp.mpf(int(deg.sum())),
        R=R, rad=int(ecc.min()), dia=int(ecc.max()),
    )


def _check(x):
    if isinstance(x, mp.mpc):
        if x.imag != 0:
            raise Undefined('complex value')
        x = x.real
    if not mp.isfinite(x):
        # +-inf are allowed inside a max (as in float evaluation); caller decides at the top level
        return x
    return x


def _ev(e, H, env):
    x = _ev_raw(e, H, env)
    return _z(x) if isinstance(x, mp.mpf) else x


def _ev_raw(e, H, env):
    t = e[0]
    if t == 'const':
        return mp.mpf(e[1])
    if t == 'atom':
        a = e[1]
        if a in C.GLOBAL_ATOMS:
            return mp.mpf(H[a])
        n = H['n']
        if a.startswith('deg_'):
            return mp.mpf(H['deg'][env[a[-1]]])
        if a.startswith('temp_'):
            d = H['deg'][env[a[-1]]]
            return mp.mpf(d) / (n - d)
        if a.startswith('w_'):
            return 1 / mp.sqrt(mp.mpf(H['deg'][env[a[2]]] * H['deg'][env[a[3]]]))
        raise KeyError(a)
    if t == 'maxv':
        return max(_check(_ev(e[1], H, {'v': i})) for i in range(H['n']))
    if t == 'maxe':
        A = H['A']
        vals = [_check(_ev(e[1], H, {'u': j, 'v': i})) for i in range(H['n']) for j in range(H['n']) if A[i, j]]
        if not vals:
            raise Undefined('no edges')
        return max(vals)
    if t == 'log':
        x = _ev(e[1], H, env)
        if x < 0:
            raise Undefined('log of negative')
        return mp.log(x) if x > 0 else mp.ninf
    if t == 'sqrt':
        x = _ev(e[1], H, env)
        if x < 0:
            raise Undefined('sqrt of negative')
        return mp.sqrt(x)
    a = _ev(e[1], H, env)
    b = _ev(e[2], H, env)
    if t == '+':
        return a + b
    if t == '-':
        return a - b
    if t == '*':
        return a * b
    if t == '/':
        if b == 0:
            raise Undefined('division by zero')
        return a / b
    if t == '^':
        if a < 0 and b != mp.floor(b):
            raise Undefined('negative base, non-integer exponent')
        if a == 0 and b < 0:
            raise Undefined('0 to a negative power')
        return mp.power(a, b)
    raise ValueError(t)


def hp_margin(conj, A, H=None):
    """Return (LHS, RHS, margin=RHS-LHS) as mpf, or raise Undefined. H: cached hp_invariants(A)."""
    H = H or hp_invariants(A)
    L = _check(_ev(conj.ast[1], H, {}))
    R = _check(_ev(conj.ast[2], H, {}))
    if not (mp.isfinite(L) and mp.isfinite(R)):
        raise Undefined('non-finite side')
    return L, R, _z(R - L)


def classify(conj, A, H=None, tol=C.TOL):
    """'violated' | 'holds' | 'undefined' at 60 digits, plus the margin (or None)."""
    try:
        L, R, m = hp_margin(conj, A, H)
    except (Undefined, ZeroDivisionError, ValueError):
        return 'undefined', None
    return ('violated' if -m > tol * max(1, abs(L), abs(R)) else 'holds'), m


def confirm(conj, A, H=None, tol=C.TOL):
    """True if the violation is confirmed at 60 digits (margin < -tol*max(1,|L|,|R|))."""
    status, m = classify(conj, A, H, tol)
    return status == 'violated', m


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    cid, g6 = int(sys.argv[1]), sys.argv[2]
    conj = [c for c in C.load_conjectures(status=set(C.STATUS_EN.values())) if c.id == cid][0]
    A = graphgen.decode_g6([g6])[0]
    L, R, m = hp_margin(conj, A)
    print(f'#{cid}: {conj.infix}\n  LHS = {mp.nstr(L, 30)}\n  RHS = {mp.nstr(R, 30)}\n  margin = {mp.nstr(m, 30)}')
