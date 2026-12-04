"""Check (c): exact-certificate checker.

Reads certificates/<id>.json and checks every claim against the graph6 string, using exact
integer and rational arithmetic (sympy) and interval arithmetic with outward rounding (mpmath.iv).
The format and the lemma it relies on are in certificates/README.md. This file shares no code with
check_60digits.py, independent_eval.py or certificates/make_certificates.py.

Steps:
  1. structure: each part is a clique or an independent set; each pair of parts is completely
     joined (pairs in joined_parts) or has no edges between them; n and m;
  2. quotient matrices Q and diag(d) - Q rebuilt and compared; every vertex degree checked;
  3. charpoly(Q) * prod (t - c_i)^(s_i - 1) (and the Laplacian analogue) equals the product of the
     listed factors raised to their multiplicities (an identity of integer polynomials);
  4. every factor is squarefree, has as many isolating intervals as its degree, and each interval
     holds exactly one root (exact Sturm count); intervals of different roots are disjoint. This
     gives rank(A), rank(L), lambda1, lambda2, mu1, mu2, which are compared with the file;
  5. radius, diameter, connectivity (BFS) and the degree pairs of the Randic index;
  6. the prefix formula is evaluated in interval arithmetic (300 bits); the inequality is violated
     when lower(LHS) - upper(RHS) > 1e-6 (the authors' rule). The 60-digit values of the CSV must
     lie in the enclosures (up to the rounding of the 60th digit).

Needs: Python >= 3.10, sympy, mpmath, networkx.
Usage (from the repository root):  python verify/check_certificates.py [id ...]
"""
import csv
import json
import os
import sys
import time
from collections import Counter

import networkx as nx
import sympy
from mpmath import iv, mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
iv.prec = 300
mp.dps = 90
T = sympy.symbols('t')


class CertificateError(Exception):
    pass


def need(cond, what):
    if not cond:
        raise CertificateError(what)


def rat(s):
    return sympy.Rational(s)


def iv_from(lo, hi):
    a = iv.mpf(int(lo.p)) / iv.mpf(int(lo.q))
    b = iv.mpf(int(hi.p)) / iv.mpf(int(hi.q))
    return iv.mpf([a.a, b.b])


# ------------------------------------------------------------------------------ steps 1-2
def check_structure(G, cert):
    n = G.number_of_nodes()
    need(n == cert['n'] and G.number_of_edges() == cert['m'], 'n or m')
    parts = cert['parts']
    start = 0
    for p in parts:
        need(p['first_vertex'] == start and p['size'] >= 1 and p['type'] in ('independent', 'clique'),
             'parts must be consecutive runs covering all vertices')
        start += p['size']
    need(start == n, 'parts must cover all vertices')
    part_of = [i for i, p in enumerate(parts) for _ in range(p['size'])]
    joined = {tuple(sorted(x)) for x in cert['joined_parts']}
    need(all(0 <= i < j < len(parts) for i, j in joined), 'joined_parts indices')
    # count the edges inside each part and between each pair of parts
    e_in = Counter()
    for u, w in G.edges():
        e_in[tuple(sorted((part_of[u], part_of[w])))] += 1
    for i, p in enumerate(parts):
        full = p['size'] * (p['size'] - 1) // 2 if p['type'] == 'clique' else 0
        need(e_in[(i, i)] == full, f'part {i} is not a {p["type"]}')
        for j in range(i + 1, len(parts)):
            want = p['size'] * parts[j]['size'] if (i, j) in joined else 0
            need(e_in[(i, j)] == want, f'parts {i} and {j} are neither completely joined nor disjoint as claimed')
    k = len(parts)
    s = [p['size'] for p in parts]
    c = [-1 if p['type'] == 'clique' else 0 for p in parts]
    Q = [[0] * k for _ in range(k)]
    for i in range(k):
        Q[i][i] = s[i] - 1 if c[i] == -1 else 0
    for i, j in joined:
        Q[i][j], Q[j][i] = s[j], s[i]
    d = [sum(r) for r in Q]
    LQ = [[(d[i] if i == j else 0) - Q[i][j] for j in range(k)] for i in range(k)]
    need(Q == cert['quotient_adjacency'] and LQ == cert['quotient_laplacian'] and d == cert['part_degree'],
         'quotient matrices or part degrees')
    need(all(G.degree(v) == d[part_of[v]] for v in range(n)), 'a vertex degree differs from its part degree')
    return s, c, d, Q, LQ


# ------------------------------------------------------------------------------ steps 3-4
def check_spectrum(M, extra, spec, n, label):
    P = sympy.Poly(sympy.Matrix(M).charpoly(T).as_expr(), T)
    for root, mult in extra:
        if mult:
            P = P * sympy.Poly(T - root, T) ** mult
    prod = sympy.Poly(1, T)
    roots = []
    for f in spec['factors']:
        p = sympy.Poly(f['coefficients'], T)
        mult = f['multiplicity']
        need(mult >= 1 and p.degree() >= 1, f'{label}: bad factor')
        prod = prod * p ** mult
        need(p.is_sqf, f'{label}: factor {p.as_expr()} is not squarefree')
        ivs = [(rat(a), rat(b)) for a, b in f['roots']]
        need(len(ivs) == p.degree(), f'{label}: factor {p.as_expr()} needs one interval per root')
        for a, b in ivs:
            if a == b:
                need(p.eval(a) == 0, f'{label}: {a} is not a root of {p.as_expr()}')
            else:
                need(a < b and p.eval(a) != 0 and p.eval(b) != 0 and p.count_roots(a, b) == 1,
                     f'{label}: interval [{a}, {b}] does not isolate one root of {p.as_expr()}')
            roots.append((a, b, mult, p))
    need(P.degree() == n and P == prod, f'{label}: characteristic polynomial differs from the listed factors')
    roots.sort(key=lambda r: r[0], reverse=True)
    for r1, r2 in zip(roots, roots[1:]):
        need(r2[1] < r1[0], f'{label}: isolating intervals overlap')
    zero = 0
    for a, b, mult, p in roots:
        if a <= 0 <= b:
            need(a == b == 0, f'{label}: an interval contains 0 but is not the exact root 0')
            zero += mult
    rank = n - zero

    def kth(j):
        cnt = 0
        for a, b, mult, p in roots:
            cnt += mult
            if cnt >= j:
                return a, b
    return rank, kth(1), kth(2)


# ------------------------------------------------------------------------------ step 6
def evaluate(prefix, inv):
    toks = prefix.split()
    need(toks[0] == '<=', 'formula must start with <=')
    pos = [1]

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def matrix():
        t = take()
        if t == 'laplac':
            need(take() == 'Adj', 'laplac Adj')
            return 'L'
        need(t == 'Adj', 'matrix')
        return 'A'

    def ex():
        t = take()
        if t in ('+', '-', '*', '/', '^'):
            a, b = ex(), ex()
            if t == '+':
                return a + b
            if t == '-':
                return a - b
            if t == '*':
                return a * b
            if t == '/':
                need(not (b.a <= 0 <= b.b), 'division by an interval containing 0')
                return a / b
            if b.a == b.b and b.a == int(b.a):          # exact integer exponent
                return a ** int(b.a)
            need(a.a > 0, 'x^y with non-integer y needs x > 0')
            return iv.exp(b * iv.log(a))
        if t == 'log':
            a = ex()
            need(a.a > 0, 'log of an interval not inside (0, inf)')
            return iv.log(a)
        if t == 'sqrt':
            a = ex()
            need(a.a >= 0, 'sqrt of an interval not inside [0, inf)')
            return iv.sqrt(a)
        if t in ('1', '2'):
            return iv.mpf(int(t))
        if t == 'rank':
            return iv.mpf(inv['rank_' + matrix()])
        if t in ('large', 'large-2', 'sum'):
            need(take() == 'eigen', 'eigen')
            m = matrix()
            if t == 'sum':
                return iv.mpf(0 if m == 'A' else 2 * inv['m'])
            return iv_from(*inv[(t, m)])
        if t == 'IndRand':
            need(take() == 'Adj', 'IndRand Adj')
            return inv['randic']
        if t in ('rad', 'dia'):
            need(take() == 'Adj', f'{t} Adj')
            return iv.mpf(inv[t])
        raise CertificateError(f'token {t!r} is not supported by this checker')
    lhs, rhs = ex(), ex()
    need(pos[0] == len(toks), 'trailing tokens')
    return lhs, rhs


def inside(value, enc):
    """A 60-significant-digit decimal lies in the enclosure, widened by one unit of its last digit."""
    x = mp.mpf(value)
    ulp = mp.mpf(10) ** (mp.floor(mp.log10(abs(x))) - 59) if x != 0 else mp.mpf('1e-60')
    return mp.mpf(enc.a) - ulp <= x <= mp.mpf(enc.b) + ulp


# ------------------------------------------------------------------------------ check
def check(row, root=ROOT):
    """Return (passed, one-line report) for one row of data/counterexamples.csv."""
    t0 = time.time()
    path = os.path.join(root, 'certificates', f"{row['id']}.json")
    try:
        cert = json.load(open(path, encoding='utf-8'))
        need(str(cert['id']) == row['id'] and cert['prefix_formula'] == row['prefix_formula']
             and cert['graph6'] == row['graph6'], 'certificate does not match the CSV row')
        G = nx.from_graph6_bytes(cert['graph6'].encode())
        n = G.number_of_nodes()
        s, c, d, Q, LQ = check_structure(G, cert)
        k = len(s)
        rA, l1, l2 = check_spectrum(Q, [(c[i], s[i] - 1) for i in range(k)], cert['adjacency_spectrum'], n, 'A')
        rL, m1, m2 = check_spectrum(LQ, [(d[i] - c[i], s[i] - 1) for i in range(k)], cert['laplacian_spectrum'],
                                    n, 'L')
        a, lsp = cert['adjacency_spectrum'], cert['laplacian_spectrum']
        need(rA == a['rank'] and rL == lsp['rank'], 'ranks')
        for got, key, sp in ((l1, 'lambda1', a), (l2, 'lambda2', a), (m1, 'mu1', lsp), (m2, 'mu2', lsp)):
            need(list(got) == [rat(x) for x in sp[key]], f'{key} interval')
        need(nx.is_connected(G), 'graph is not connected')
        ecc = nx.eccentricity(G)
        rad, dia = min(ecc.values()), max(ecc.values())
        need(rad == cert['radius'] and dia == cert['diameter'], 'radius or diameter')
        pairs = Counter(tuple(sorted((G.degree(u), G.degree(w)))) for u, w in G.edges())
        need(sorted([x, y, cnt] for (x, y), cnt in pairs.items()) == sorted(cert['randic']['degree_pair_counts']),
             'Randic degree pairs')
        R = iv.mpf(0)
        for (x, y), cnt in pairs.items():
            R += iv.mpf(cnt) / iv.sqrt(iv.mpf(x * y))
        inv = {'m': G.number_of_edges(), 'rank_A': rA, 'rank_L': rL, ('large', 'A'): l1, ('large-2', 'A'): l2,
               ('large', 'L'): m1, ('large-2', 'L'): m2, 'randic': R, 'rad': rad, 'dia': dia}
        lhs, rhs = evaluate(cert['prefix_formula'], inv)
        gap = rhs - lhs
        need(lhs.a - rhs.b > mp.mpf('1e-6'), 'not violated: lower(LHS) - upper(RHS) <= 1e-6')
        for col, enc in (('LHS_60_digits', lhs), ('RHS_60_digits', rhs), ('margin_RHS_minus_LHS_60_digits', gap)):
            need(inside(row[col], enc), f'{col} of the CSV is outside the enclosure')
    except (CertificateError, KeyError, ValueError, TypeError) as ex:
        return False, f'{type(ex).__name__}: {ex}'
    return True, (f'rank(A) = {rA}, rad = {rad}, diam = {dia}, RHS - LHS in '
                  f'[{mp.nstr(mp.mpf(gap.a), 15)}, {mp.nstr(mp.mpf(gap.b), 15)}]; {time.time() - t0:.1f} s')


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
