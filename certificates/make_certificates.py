"""Generate the exact certificates certificates/<id>.json from data/counterexamples.csv.

The certificate format and the lemma behind it are described in certificates/README.md.
verify/check_certificates.py checks the certificates; it does not use this file.

Method, for every witness graph:
  1. Decode the graph6 string. Split the vertices into twin classes: vertices with the same open
     neighbourhood (an independent part) or the same closed neighbourhood (a clique part). Every
     part must be a run of consecutive vertices, and between two parts every block of the adjacency
     matrix must be all 0 or all 1.
  2. Quotient matrices Q (adjacency) and diag(d) - Q (Laplacian), exact characteristic polynomials
     (sympy), factorised over the rationals. Each part of size s contributes s - 1 further
     eigenvalues: c = -1 (clique) or 0 (independent) for A, and d - c for L.
  3. Every irreducible factor gets rational isolating intervals for its real roots (sympy
     Poly.intervals, width at most EPS). rank = n - multiplicity of the root 0.
  4. Radius and diameter by BFS; Randic index from the counts of edges per degree pair.
  5. The prefix formula is evaluated in interval arithmetic (mpmath.iv, PREC bits).

Needs: Python >= 3.10, networkx, sympy, mpmath.
Usage (from the repository root):  python certificates/make_certificates.py
"""
import csv
import json
import os
import sys
from collections import Counter, deque

import networkx as nx
import sympy
from mpmath import iv, mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'counterexamples.csv')
OUT = os.path.join(ROOT, 'certificates')
EPS = sympy.Rational(1, 10 ** 90)
PREC = 400
iv.prec = PREC
mp.dps = 130
T = sympy.symbols('t')


def twin_parts(G):
    n = G.number_of_nodes()
    nb = [frozenset(G[v]) for v in range(n)]
    cls, typ = {}, {}
    for v in range(n):
        cls.setdefault(('open', nb[v]), []).append(v)
    parts = []
    single = []
    for (kind, _), vs in cls.items():
        (parts if len(vs) > 1 else single).append(vs)
    closed = {}
    for (v,) in single:
        closed.setdefault(nb[v] | {v}, []).append(v)
    out = [(vs, 'independent') for vs in parts]
    out += [(vs, 'clique' if len(vs) > 1 else 'independent') for vs in closed.values()]
    out.sort(key=lambda p: p[0][0])
    for vs, t in out:
        assert vs == list(range(vs[0], vs[0] + len(vs))), 'a part is not a run of consecutive vertices'
    return [dict(first_vertex=vs[0], size=len(vs), type=t) for vs, t in out]


def joined(G, parts):
    pairs = []
    for i, p in enumerate(parts):
        for j in range(i + 1, len(parts)):
            q = parts[j]
            e = sum(1 for u in range(p['first_vertex'], p['first_vertex'] + p['size'])
                    for w in G[u] if q['first_vertex'] <= w < q['first_vertex'] + q['size'])
            assert e in (0, p['size'] * q['size']), 'a block between two parts is neither empty nor complete'
            if e:
                pairs.append([i, j])
    return pairs


def factorise(M, extra, n):
    """Counter {primitive irreducible coefficient tuple: multiplicity} of charpoly(M) * prod (t - c)^mult."""
    acc = Counter()
    P = sympy.Matrix(M).charpoly(T).as_expr()
    for c, mult in extra:
        P = P * (T - c) ** mult if mult else P
    _, facs = sympy.factor_list(sympy.expand(P), T)
    for f, e in facs:
        p = sympy.Poly(f, T).primitive()[1]
        if p.LC() < 0:
            p = -p
        acc[tuple(int(c) for c in p.all_coeffs())] += int(e)
    assert sum((len(c) - 1) * m for c, m in acc.items()) == n
    return acc


def spectrum(acc):
    factors, roots = [], []
    for coeffs, mult in sorted(acc.items(), key=lambda kv: (len(kv[0]), kv[0])):
        p = sympy.Poly(list(coeffs), T)
        iso = p.intervals(eps=EPS)
        assert len(iso) == p.degree() and all(m1 == 1 for _, m1 in iso)
        ivs = sorted(((sympy.Rational(a), sympy.Rational(b)) for (a, b), _ in iso), reverse=True)
        factors.append(dict(coefficients=list(coeffs), multiplicity=mult,
                            roots=[[str(a), str(b)] for a, b in ivs]))
        roots += [(a, b, mult) for a, b in ivs]
    roots.sort(reverse=True)
    zero = int(sum(m for a, b, m in roots if a == b == 0))

    def kth(j):
        c = 0
        for a, b, m in roots:
            c += m
            if c >= j:
                return a, b
    return factors, zero, kth(1), kth(2)


def ivq(a, b):
    lo = iv.mpf(int(a.p)) / iv.mpf(int(a.q))
    hi = iv.mpf(int(b.p)) / iv.mpf(int(b.q))
    return iv.mpf([lo.a, hi.b])


def evaluate(prefix, inv):
    toks = prefix.split()
    assert toks[0] == '<='
    pos = [1]

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def mtx():
        t = take()
        if t == 'laplac':
            assert take() == 'Adj'
            return 'L'
        assert t == 'Adj'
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
                assert not (b.a <= 0 <= b.b)
                return a / b
            if b.a == b.b and b.a == int(b.a):
                return a ** int(b.a)
            assert a.a > 0
            return iv.exp(b * iv.log(a))
        if t == 'sqrt':
            a = ex()
            assert a.a >= 0
            return iv.sqrt(a)
        if t == 'log':
            a = ex()
            assert a.a > 0
            return iv.log(a)
        if t in ('1', '2'):
            return iv.mpf(int(t))
        if t == 'rank':
            return iv.mpf(inv['rank_' + mtx()])
        if t in ('large', 'large-2', 'sum'):
            assert take() == 'eigen'
            m = mtx()
            if t == 'sum':
                return iv.mpf(0 if m == 'A' else 2 * inv['m'])
            return ivq(*inv[(t, m)])
        if t == 'IndRand':
            assert take() == 'Adj'
            return inv['randic']
        if t in ('rad', 'dia'):
            assert take() == 'Adj'
            return iv.mpf(inv[t])
        raise NotImplementedError(t)
    lhs, rhs = ex(), ex()
    assert pos[0] == len(toks)
    return lhs, rhs


def dec(x, digits):
    """Both ends of an interval rounded to `digits` significant digits; they must agree."""
    a, b = mp.nstr(mp.mpf(x.a), digits), mp.nstr(mp.mpf(x.b), digits)
    assert a == b, (a, b)
    return a


def certificate(row):
    G = nx.from_graph6_bytes(row['graph6'].encode())
    n, m = G.number_of_nodes(), G.number_of_edges()
    assert nx.is_connected(G)
    parts = twin_parts(G)
    pairs = joined(G, parts)
    k = len(parts)
    s = [p['size'] for p in parts]
    c = [-1 if p['type'] == 'clique' else 0 for p in parts]
    Q = [[0] * k for _ in range(k)]
    for i in range(k):
        Q[i][i] = s[i] - 1 if c[i] == -1 else 0
    for i, j in pairs:
        Q[i][j], Q[j][i] = s[j], s[i]
    d = [sum(r) for r in Q]
    assert all(G.degree(v) == d[i] for i, p in enumerate(parts)
               for v in range(p['first_vertex'], p['first_vertex'] + p['size']))
    LQ = [[(d[i] if i == j else 0) - Q[i][j] for j in range(k)] for i in range(k)]
    fa, za, l1, l2 = spectrum(factorise(Q, [(c[i], s[i] - 1) for i in range(k)], n))
    fl, zl, m1, m2 = spectrum(factorise(LQ, [(d[i] - c[i], s[i] - 1) for i in range(k)], n))
    ecc = []
    for src in range(n):
        dist = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for w in G[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    q.append(w)
        ecc.append(max(dist.values()))
    pc = Counter(tuple(sorted((G.degree(u), G.degree(w)))) for u, w in G.edges())
    R = iv.mpf(0)
    for (a, b), cnt in sorted(pc.items()):
        R += iv.mpf(cnt) / iv.sqrt(iv.mpf(a * b))
    inv = {'m': m, 'rank_A': int(n - za), 'rank_L': int(n - zl), ('large', 'A'): l1, ('large-2', 'A'): l2,
           ('large', 'L'): m1, ('large-2', 'L'): m2, 'randic': R, 'rad': min(ecc), 'dia': max(ecc)}
    lhs, rhs = evaluate(row['prefix_formula'], inv)
    gap = rhs - lhs
    viol = bool(lhs.a - rhs.b > mp.mpf('1e-6'))
    s2 = lambda iv_: [mp.nstr(mp.mpf(iv_.a), 70), mp.nstr(mp.mpf(iv_.b), 70)]
    return dict(
        format='spectral-corpus-counterexamples exact certificate, version 1 (see certificates/README.md)',
        id=int(row['id']), prefix_formula=row['prefix_formula'], statement=row['statement'],
        graph6=row['graph6'], n=n, m=m, parts=parts, joined_parts=pairs, part_degree=d,
        quotient_adjacency=Q, quotient_laplacian=LQ,
        adjacency_spectrum=dict(factors=fa, rank=n - za, lambda1=[str(x) for x in l1],
                                lambda2=[str(x) for x in l2]),
        laplacian_spectrum=dict(factors=fl, rank=n - zl, mu1=[str(x) for x in m1], mu2=[str(x) for x in m2]),
        radius=min(ecc), diameter=max(ecc),
        randic=dict(degree_pair_counts=[[a, b, cnt] for (a, b), cnt in sorted(pc.items())], enclosure=s2(R)),
        evaluation=dict(interval_precision_bits=PREC, LHS=s2(lhs), RHS=s2(rhs), RHS_minus_LHS=s2(gap),
                        LHS_60_digits=dec(lhs, 60), RHS_60_digits=dec(rhs, 60),
                        RHS_minus_LHS_60_digits=dec(gap, 60),
                        violated_LHS_minus_RHS_above_1e_6=viol))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    for row in csv.DictReader(open(DATA, encoding='utf-8')):
        cert = certificate(row)
        with open(os.path.join(OUT, f"{row['id']}.json"), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(cert, f, indent=1, ensure_ascii=False)
            f.write('\n')
        ev = cert['evaluation']
        print(f"#{row['id']}: n={cert['n']} parts={[p['size'] for p in cert['parts']]} "
              f"RHS-LHS={ev['RHS_minus_LHS_60_digits'][:20]} violated={ev['violated_LHS_minus_RHS_above_1e_6']}")


if __name__ == '__main__':
    main()
