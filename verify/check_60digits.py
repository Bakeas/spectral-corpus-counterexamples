"""Check (a): 60-digit evaluation on the explicit graph, with exact rank.

For every row of data/counterexamples.csv:
  * decode the graph6 string (own decoder) and check that the graph is simple and connected and
    has the stated n and m;
  * compute the invariants the formula uses: eigenvalues of A and L with mpmath at 60 digits
    (mpmath.eigsy on the explicit n x n matrix), rank(A) and rank(L) exactly by fraction-free
    Gaussian elimination on integers, radius and diameter by BFS, and the Randic index as a
    60-digit sum;
  * evaluate the prefix formula at 60 digits;
  * require the authors' violation rule (both sides finite and LHS - RHS > 1e-6), and require the
    stated 60-digit LHS, RHS and margin to agree to within 1e-45 (relative to max(1, |value|));
  * report numpy's matrix_rank(A, tol=1e-8), which is the rank the authors' graphs.py uses, next
    to the exact rank. They must be equal.

Zero recognition: an eigenvalue or intermediate value with |x| < 1e-40 is treated as exactly 0.
At 60 digits the rounding noise is about 1e-58.

Needs: Python >= 3.10, numpy, mpmath.
Usage (from the repository root):  python verify/check_60digits.py [id ...]
"""
import csv
import os
import sys
import time

import mpmath as mp
import numpy as np

mp.mp.dps = 60
ZERO = mp.mpf('1e-40')
AUTHORS_TOL = mp.mpf('1e-6')
AGREE = mp.mpf('1e-45')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Undefined(Exception):
    pass


# ------------------------------------------------------------------------------ graph
def decode_graph6(s):
    """Adjacency matrix (numpy int) of a graph6 string."""
    b = [ord(ch) - 63 for ch in s.strip()]
    if b[0] < 63:
        n, b = b[0], b[1:]
    elif b[1] < 63:
        n, b = (b[1] << 12) | (b[2] << 6) | b[3], b[4:]
    else:
        n = 0
        for x in b[2:8]:
            n = (n << 6) | x
        b = b[8:]
    bits = [(x >> k) & 1 for x in b for k in range(5, -1, -1)]
    A = np.zeros((n, n), dtype=np.int64)
    i = 0
    for j in range(1, n):
        for k in range(j):
            if bits[i]:
                A[k, j] = A[j, k] = 1
            i += 1
    return A


def exact_rank(M):
    """Rank of an integer matrix by fraction-free (Bareiss) elimination on Python integers."""
    M = [[int(x) for x in row] for row in M]
    rows, cols = len(M), len(M[0])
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


def eccentricities(A):
    n = A.shape[0]
    nb = [np.nonzero(A[v])[0].tolist() for v in range(n)]
    ecc = []
    for s in range(n):
        dist = [-1] * n
        dist[s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for w in nb[u]:
                    if dist[w] < 0:
                        dist[w] = dist[u] + 1
                        nxt.append(w)
            frontier = nxt
        if min(dist) < 0:
            raise Undefined('graph is not connected')
        ecc.append(max(dist))
    return ecc


def z(x):
    return mp.mpf(0) if (mp.isfinite(x) and abs(x) < ZERO) else x


def eigenvalues(M):
    """Sorted eigenvalues of a symmetric integer matrix at the working precision. mpmath's QL
    iteration allows 2*dps steps per eigenvalue; on failure retry at 3x and 8x the precision."""
    for f in (1, 3, 8):
        try:
            with mp.workdps(mp.mp.dps * f):
                E = mp.eigsy(mp.matrix(M.tolist()), eigvals_only=True)
            return sorted(z(+E[i]) for i in range(M.shape[0]))
        except RuntimeError:
            if f == 8:
                raise


class Invariants:
    """Invariants of one graph, computed on first use."""

    def __init__(self, A):
        self.A = A
        self.n = A.shape[0]
        self.deg = A.sum(axis=1)
        self.L = np.diag(self.deg) - A
        self._c = {}

    def get(self, key):
        if key not in self._c:
            if key in ('l1', 'l2'):
                e = eigenvalues(self.A)
                self._c.update(l1=e[-1], l2=e[-2])
            elif key in ('mu1', 'mu2'):
                e = eigenvalues(self.L)
                self._c.update(mu1=e[-1], mu2=e[-2])
            elif key == 'rA':
                self._c[key] = mp.mpf(exact_rank(self.A))
            elif key == 'rL':
                self._c[key] = mp.mpf(exact_rank(self.L))
            elif key in ('rad', 'dia'):
                ecc = eccentricities(self.A)
                self._c.update(rad=mp.mpf(min(ecc)), dia=mp.mpf(max(ecc)))
            elif key == 'R':
                d = self.deg
                self._c[key] = mp.fsum(1 / mp.sqrt(int(d[i]) * int(d[j]))
                                       for i in range(self.n) for j in range(i + 1, self.n) if self.A[i, j])
            elif key == 'sA':
                self._c[key] = mp.mpf(0)
            elif key == 'sL':
                self._c[key] = mp.mpf(int(self.deg.sum()))
        return self._c[key]


# ------------------------------------------------------------------------------ formula
def parse(prefix):
    """'<= L R' -> nested tuples. Grammar of the authors' prefix formulas."""
    toks = prefix.split()
    pos = [0]

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def matrix():
        t = take()
        if t == 'laplac':
            assert take() == 'Adj'
            return 'L'
        assert t == 'Adj', t
        return 'A'

    def ex():
        t = take()
        if t in ('+', '-', '*', '/', '^'):
            a = ex()
            return (t, a, ex())
        if t in ('log', 'sqrt'):
            return (t, ex())
        if t in ('1', '2'):
            return ('const', mp.mpf(t))
        if t == 'rank':
            return ('inv', 'rA' if matrix() == 'A' else 'rL')
        if t in ('large', 'large-2', 'sum'):
            assert take() == 'eigen'
            m = matrix()
            return ('inv', {('large', 'A'): 'l1', ('large-2', 'A'): 'l2', ('large', 'L'): 'mu1',
                            ('large-2', 'L'): 'mu2', ('sum', 'A'): 'sA', ('sum', 'L'): 'sL'}[(t, m)])
        if t in ('IndRand', 'rad', 'dia'):
            assert take() == 'Adj'
            return ('inv', {'IndRand': 'R', 'rad': 'rad', 'dia': 'dia'}[t])
        if t in ('max-v', 'max-v-u'):
            assert take() == 'Adj'
            return (t, ex())
        if t in ('degree', 'temp'):
            return (t, take())
        if t == 'weight':
            a = take()
            return (t, a, take())
        raise ValueError(f'unknown token {t!r}')
    assert take() == '<='
    lhs, rhs = ex(), ex()
    assert pos[0] == len(toks), 'trailing tokens'
    return lhs, rhs


def ev(e, G, env):
    x = ev_raw(e, G, env)
    return z(x) if isinstance(x, mp.mpf) else x


def ev_raw(e, G, env):
    t = e[0]
    if t == 'const':
        return e[1]
    if t == 'inv':
        return G.get(e[1])
    if t == 'degree':
        return mp.mpf(int(G.deg[env[e[1]]]))
    if t == 'temp':
        d = int(G.deg[env[e[1]]])
        return mp.mpf(d) / (G.n - d)
    if t == 'weight':
        return 1 / mp.sqrt(mp.mpf(int(G.deg[env[e[1]]]) * int(G.deg[env[e[2]]])))
    if t == 'max-v':
        return max(ev(e[1], G, {'v': i}) for i in range(G.n))
    if t == 'max-v-u':
        vals = [ev(e[1], G, {'u': j, 'v': i}) for i in range(G.n) for j in range(G.n) if G.A[i, j]]
        if not vals:
            raise Undefined('no edges')
        return max(vals)
    if t == 'log':
        x = ev(e[1], G, env)
        if x < 0:
            raise Undefined('log of a negative number')
        return mp.log(x) if x > 0 else mp.ninf
    if t == 'sqrt':
        x = ev(e[1], G, env)
        if x < 0:
            raise Undefined('sqrt of a negative number')
        return mp.sqrt(x)
    a, b = ev(e[1], G, env), ev(e[2], G, env)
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


# ------------------------------------------------------------------------------ check
def check(row, root=ROOT):
    """Return (passed, one-line report) for one row of data/counterexamples.csv."""
    t0 = time.time()
    problems = []
    A = decode_graph6(row['graph6'])
    n = A.shape[0]
    if not ((A == A.T).all() and (np.diag(A) == 0).all()):
        problems.append('not a simple graph')
    if n != int(row['n']) or int(A.sum()) // 2 != int(row['m']):
        problems.append('n or m differs from the CSV')
    G = Invariants(A)
    try:
        G.get('rad')
        lhs_e, rhs_e = parse(row['prefix_formula'])
        L, R = ev(lhs_e, G, {}), ev(rhs_e, G, {})
    except Undefined as ex:
        return False, f'undefined: {ex}'
    if not (mp.isfinite(L) and mp.isfinite(R)):
        return False, 'a side is not finite'
    m = R - L
    if not (L - R > AUTHORS_TOL):
        problems.append('not violated under LHS - RHS > 1e-6')
    for name, val, col in (('LHS', L, 'LHS_60_digits'), ('RHS', R, 'RHS_60_digits'),
                           ('margin', m, 'margin_RHS_minus_LHS_60_digits')):
        if abs(val - mp.mpf(row[col])) > AGREE * max(1, abs(val)):
            problems.append(f'{name} {mp.nstr(val, 30)} differs from the CSV')
    rank_np = int(np.linalg.matrix_rank(A.astype(float), tol=1e-8))
    rank_ex = int(G.get('rA'))
    if rank_np != rank_ex:
        problems.append(f'numpy rank {rank_np} != exact rank {rank_ex}')
    msg = (f'LHS = {mp.nstr(L, 20)}, RHS = {mp.nstr(R, 20)}, RHS - LHS = {mp.nstr(m, 20)}; '
           f'rank(A) exact {rank_ex} = numpy(tol 1e-8) {rank_np}; {time.time() - t0:.1f} s')
    return not problems, msg + ('' if not problems else ' | ' + '; '.join(problems))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'counterexamples.csv'), encoding='utf-8')))
    rows = [r for r in rows if len(sys.argv) == 1 or r['id'] in sys.argv[1:]]
    ok = 0
    for r in rows:
        passed, msg = check(r)
        ok += passed
        print(f"{'PASS' if passed else 'FAIL'} #{r['id']} (n = {r['n']}): {msg}", flush=True)
    print(f'{ok} of {len(rows)} pass')
    return 0 if ok == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
