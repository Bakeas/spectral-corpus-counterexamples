"""Check (b): independent floating-point evaluator.

Shares no code with check_60digits.py or check_certificates.py:
  * the graph is decoded by networkx (graph6);
  * invariants come from networkx and numpy: eigenvalues by numpy.linalg.eigvalsh, rank by
    numpy.linalg.matrix_rank with tol = 1e-8 (as in the authors' graphs.py), radius and diameter
    by networkx, and the Randic index summed over the networkx edges;
  * the prefix formula is evaluated by a separate recursive evaluator written directly from the
    token grammar:
      <= L R ; binary + - * / ^ ; unary log sqrt ; constants 1 2 ;
      rank Adj | rank laplac Adj | large / large-2 / sum eigen (Adj | laplac Adj) | IndRand Adj |
      rad Adj | dia Adj ; max-v Adj <e> (over vertices v) ; max-v-u Adj <e> (over ordered edges) ;
      degree u|v ; temp u|v = d / (n - d) ; weight u v = 1 / sqrt(d_u d_v),
    with numpy float64 semantics (log 0 = -inf; log of a negative number, or a negative number to
    a non-integer power, gives nan). A max that contains nan is undefined.
A row passes when both sides are finite, LHS - RHS > 1e-6 (the authors' rule), and RHS - LHS
agrees with the 60-digit margin in the CSV to within 1e-6 * max(1, |LHS|, |RHS|).

Needs: Python >= 3.10, numpy, networkx.
Usage (from the repository root):  python verify/independent_eval.py [id ...]
"""
import csv
import math
import os
import sys
import time

import networkx as nx
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def graph_invariants(G):
    G = nx.convert_node_labels_to_integers(G)
    n = G.number_of_nodes()
    A = nx.to_numpy_array(G, nodelist=range(n))
    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    ea = np.sort(np.linalg.eigvalsh(A))[::-1]
    el = np.sort(np.linalg.eigvalsh(L))[::-1]
    return dict(
        G=G, n=n, deg=deg,
        rank_A=float(np.linalg.matrix_rank(A, tol=1e-8)), rank_L=float(np.linalg.matrix_rank(L, tol=1e-8)),
        l1=ea[0], l2=ea[1], mu1=el[0], mu2=el[1], sumL=float(el.sum()),
        R=sum(1 / math.sqrt(G.degree(u) * G.degree(v)) for u, v in G.edges()),
        rad=float(nx.radius(G)), dia=float(nx.diameter(G)),
    )


def evaluate(prefix, inv):
    toks = prefix.split()
    assert toks[0] == '<='
    pos = [1]

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def matrix():
        t = take()
        if t == 'laplac':
            assert take() == 'Adj'
        else:
            assert t == 'Adj'
        return t

    def parse():
        """Build a closure env -> value (env: dict with vertex indices 'u', 'v')."""
        t = take()
        if t in ('+', '-', '*', '/', '^'):
            a, b = parse(), parse()
            f = {'+': np.add, '-': np.subtract, '*': np.multiply, '/': np.divide, '^': np.power}[t]
            return lambda env: f(np.float64(a(env)), np.float64(b(env)))
        if t in ('log', 'sqrt'):
            a = parse()
            f = np.log if t == 'log' else np.sqrt
            return lambda env: f(np.float64(a(env)))
        if t in ('1', '2'):
            c = float(t)
            return lambda env: c
        if t == 'rank':
            m = matrix()
            val = inv['rank_A'] if m == 'Adj' else inv['rank_L']
            return lambda env: val
        if t in ('large', 'large-2', 'sum'):
            assert take() == 'eigen'
            m = matrix()
            key = {('large', 'Adj'): 'l1', ('large-2', 'Adj'): 'l2', ('large', 'laplac'): 'mu1',
                   ('large-2', 'laplac'): 'mu2', ('sum', 'laplac'): 'sumL'}.get((t, m))
            val = 0.0 if (t, m) == ('sum', 'Adj') else inv[key]
            return lambda env: val
        if t in ('IndRand', 'rad', 'dia'):
            assert take() == 'Adj'
            val = inv[{'IndRand': 'R', 'rad': 'rad', 'dia': 'dia'}[t]]
            return lambda env: val
        if t == 'max-v':
            assert take() == 'Adj'
            body = parse()
            return lambda env: _max(body(dict(env, v=v)) for v in range(inv['n']))
        if t == 'max-v-u':
            assert take() == 'Adj'
            body = parse()
            edges = [(a, b) for a, b in inv['G'].edges()] + [(b, a) for a, b in inv['G'].edges()]
            return lambda env: _max(body(dict(env, u=a, v=b)) for a, b in edges)
        if t == 'degree':
            w = take()
            return lambda env: inv['deg'][env[w]]
        if t == 'temp':
            w = take()
            n = inv['n']
            return lambda env: np.divide(np.float64(inv['deg'][env[w]]), np.float64(n - inv['deg'][env[w]]))
        if t == 'weight':
            w1, w2 = take(), take()
            return lambda env: 1 / math.sqrt(inv['deg'][env[w1]] * inv['deg'][env[w2]])
        raise ValueError(f'unknown token {t!r}')

    with np.errstate(all='ignore'):
        lhs, rhs = parse(), parse()
        assert pos[0] == len(toks), 'trailing tokens'
        return float(lhs({})), float(rhs({}))


def _max(vals):
    vals = list(vals)
    if any(np.isnan(x) for x in vals):
        return float('nan')
    return max(vals) if vals else float('nan')


def check(row, root=ROOT):
    """Return (passed, one-line report) for one row of data/counterexamples.csv."""
    t0 = time.time()
    G = nx.from_graph6_bytes(row['graph6'].encode())
    problems = []
    if not nx.is_connected(G):
        return False, 'graph is not connected'
    if G.number_of_nodes() != int(row['n']) or G.number_of_edges() != int(row['m']):
        problems.append('n or m differs from the CSV')
    inv = graph_invariants(G)
    L, R = evaluate(row['prefix_formula'], inv)
    if not (math.isfinite(L) and math.isfinite(R)):
        return False, 'a side is not finite'
    if not (L - R > 1e-6):
        problems.append('not violated under LHS - RHS > 1e-6')
    m60 = float(row['margin_RHS_minus_LHS_60_digits'])
    if abs((R - L) - m60) > 1e-6 * max(1, abs(L), abs(R)):
        problems.append(f'float margin {R - L:.12g} disagrees with the 60-digit margin {m60:.12g}')
    msg = (f'LHS = {L:.15g}, RHS = {R:.15g}, RHS - LHS = {R - L:.12g} '
           f'(60-digit: {m60:.12g}); {time.time() - t0:.1f} s')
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
