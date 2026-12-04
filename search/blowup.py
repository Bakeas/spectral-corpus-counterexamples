"""Twin-class blow-ups of small base graphs: enumeration and a vectorised exact-structure evaluator.

A blow-up G = H[c; a] of a connected base graph H on k vertices replaces vertex i by a clique
(c_i = 1) or an independent set (c_i = 0) of a_i >= 1 vertices, and joins two parts completely when
they are adjacent in H.

Invariants (all graphs of one (H, c) are evaluated together, a: (M, k) sizes):
  degrees     d_i = c_i (a_i - 1) + sum_{j ~ i} a_j
  adjacency   eigenvalues of the symmetric quotient S (S_ij = sqrt(a_i a_j) for ij in E(H),
              S_ii = c_i (a_i - 1)), plus -1 (clique part) or 0 (independent part), multiplicity a_i - 1
  Laplacian   eigenvalues of diag(d) - S, plus d_i + 1 (clique part) or d_i, multiplicity a_i - 1
  rank        n minus the zero eigenvalues counted with multiplicity (tolerance 1e-8, after the
              same integer snapping as invariants.py)
  distances   d(u, v) = d_H(i, j) for u in part i != j; inside a part 1 (clique) or 2 (independent);
              so ecc(i) = max(max_j d_H(i, j), 2 if c_i = 0 and a_i >= 2, 1 if c_i = 1 and a_i >= 2)
  Randić      sum over edge types (count / sqrt(d_u d_v)), grouped by the product as in invariants.py
  edge pairs  (d_i, d_j) for every edge ij of H and both orientations, (d_i, d_i) inside a clique part

Enumeration (enumerate_sizes): every (H, c, a) once up to isomorphism of the blow-up:
  * c canonical under Aut(H), a canonical under the automorphisms that fix c;
  * a part of size 1 is labelled independent (c_i = 1 needs a_i >= 2);
  * no two parts are twins that would merge into one twin class (adjacent parts with N[i] = N[j]
    that are both cliques or singletons; non-adjacent parts with N(i) = N(j) that are both
    independent sets or singletons). Such a graph is the blow-up of a smaller base graph.
  Then the parts are exactly the twin classes of G, so each graph appears once.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # needed under python -I
import itertools
from functools import lru_cache

import numpy as np

import conjectures as C
import invariants as I

RANK_TOL = I.RANK_TOL


# ------------------------------------------------------------------------------ base graphs
@lru_cache(maxsize=None)
def base_graphs(kmax=5):
    """[(name, k, edges)] for every connected graph on 1..kmax vertices (networkx atlas order)."""
    import networkx as nx
    out = []
    for idx, g in enumerate(nx.graph_atlas_g()):
        k = g.number_of_nodes()
        if 1 <= k <= kmax and nx.is_connected(g):
            out.append((f'G{idx}', k, tuple(sorted(tuple(sorted(e)) for e in g.edges()))))
    return tuple(out)


@lru_cache(maxsize=4096)
def automorphisms(k, edges):
    edges = tuple(edges)
    E = {frozenset(e) for e in edges}
    out = []
    for p in itertools.permutations(range(k)):
        if all(frozenset((p[a], p[b])) in E for a, b in edges):
            out.append(p)
    return out


def distances(k, edges):
    D = np.full((k, k), np.inf)
    nb = {i: set() for i in range(k)}
    for a, b in edges:
        nb[a].add(b)
        nb[b].add(a)
    for s in range(k):
        D[s, s] = 0
        fr = [s]
        d = 0
        while fr:
            d += 1
            nxt = []
            for u in fr:
                for v in nb[u]:
                    if D[s, v] == np.inf:
                        D[s, v] = d
                        nxt.append(v)
            fr = nxt
    return D


def labellings(k, edges):
    """Canonical labellings c in {0,1}^k under Aut(H) (lexicographically smallest of each orbit)."""
    auts = automorphisms(k, edges)
    out = []
    for c in itertools.product((0, 1), repeat=k):
        if all(c <= tuple(c[p[i]] for i in range(k)) for p in auts):
            out.append(c)
    return out


def enumerate_sizes(k, edges, c, nmax, nmin=None):
    """All canonical size vectors a (M, k) int64 with nmin <= sum(a) <= nmax for the labelled base
    graph (H, c); see the module docstring for the reductions."""
    nmin = max(k, nmin or k, 2)
    if nmax < nmin:
        return np.zeros((0, k), dtype=np.int64)
    if k == 1:
        return np.arange(nmin, nmax + 1, dtype=np.int64)[:, None] if c[0] == 1 else np.zeros((0, 1), np.int64)
    # compositions of n into k positive parts, n = nmin..nmax: choose k-1 cut points in 1..n-1
    blocks = []
    for n in range(nmin, nmax + 1):
        cuts = np.array(list(itertools.combinations(range(1, n), k - 1)), dtype=np.int64).reshape(-1, k - 1)
        z = np.zeros((len(cuts), 1), np.int64)
        blocks.append(np.diff(np.concatenate([z, cuts, np.full((len(cuts), 1), n, np.int64)], axis=1), axis=1))
    return reduce_sizes(k, edges, c, np.concatenate(blocks))


def reduce_sizes(k, edges, c, a):
    """Keep the size vectors a (M, k) that enumerate_sizes keeps: clique parts of size >= 2, no
    two parts that would merge into one twin class, canonical under the automorphisms fixing c.
    The candidate set must be closed under those automorphisms for the canonical choice to
    keep exactly one vector per orbit."""
    a = np.asarray(a, dtype=np.int64).reshape(-1, k)
    if not len(a):
        return a
    cv = np.array(c)
    keep = ~((cv[None, :] == 1) & (a < 2)).any(axis=1)
    # twins
    nb = [set() for _ in range(k)]
    for x, y in edges:
        nb[x].add(y)
        nb[y].add(x)
    single = a == 1
    for i in range(k):
        for j in range(i + 1, k):
            if j in nb[i] and nb[i] - {j} == nb[j] - {i}:           # closed twins
                ci = (cv[i] == 1) | single[:, i]
                cj = (cv[j] == 1) | single[:, j]
                keep &= ~(ci & cj)
            elif j not in nb[i] and nb[i] == nb[j]:                 # open twins
                ci = (cv[i] == 0) | single[:, i]
                cj = (cv[j] == 0) | single[:, j]
                keep &= ~(ci & cj)
    # canonical under the automorphisms fixing c
    base = int(a.max()) + 1
    w = base ** np.arange(k - 1, -1, -1, dtype=np.int64)
    key = a @ w
    for p in automorphisms(k, tuple(edges)):
        if all(c[p[i]] == c[i] for i in range(k)):
            keep &= key <= a[:, list(p)] @ w
    return a[keep]


# ------------------------------------------------------------------------------ evaluator
class Labelled:
    """Precomputed data of a labelled base graph (H, c)."""

    def __init__(self, k, edges, c, name=''):
        self.k, self.edges, self.c, self.name = k, tuple(edges), tuple(int(x) for x in c), name
        self.adj = np.zeros((k, k))
        for x, y in edges:
            self.adj[x, y] = self.adj[y, x] = 1
        D = distances(k, edges)
        if not np.isfinite(D).all():
            raise ValueError('base graph is disconnected')
        self.ecc_base = D.max(axis=1)
        self.cv = np.array(self.c, dtype=float)

    def batch(self, a):
        """Batch-invariant dict (keys of invariants.invariants_batch, prepared for conjectures)."""
        a = np.asarray(a, dtype=float)
        M, k = a.shape
        cv = self.cv
        deg = cv * (a - 1) + a @ self.adj
        n = a.sum(axis=1)
        S = np.zeros((M, k, k))
        for x, y in self.edges:
            S[:, x, y] = S[:, y, x] = np.sqrt(a[:, x] * a[:, y])
        idx = np.arange(k)
        S[:, idx, idx] = cv * (a - 1)
        qa = I.snap_integers(np.linalg.eigvalsh(S))
        L = -S
        L[:, idx, idx] += deg
        ql = I.snap_integers(np.linalg.eigvalsh(L))
        mult = a - 1
        exA = np.broadcast_to(np.where(cv == 1, -1.0, 0.0), (M, k))
        exL = deg + cv

        def top2(q, ex):
            V = np.concatenate([q, np.where(mult > 0, ex, -np.inf)], axis=1)
            Mu = np.concatenate([np.ones_like(q), mult], axis=1)
            o = np.argsort(-V, axis=1, kind='stable')
            V = np.take_along_axis(V, o, axis=1)
            Mu = np.take_along_axis(Mu, o, axis=1)
            return V[:, 0], np.where(Mu[:, 0] >= 2, V[:, 0], V[:, 1])

        l1, l2 = top2(qa, exA)
        mu1, mu2 = top2(ql, exL)
        rA = n - (np.abs(qa) <= RANK_TOL).sum(axis=1) - np.where(np.abs(exA) <= RANK_TOL, mult, 0).sum(axis=1)
        rL = n - (np.abs(ql) <= RANK_TOL).sum(axis=1) - np.where(np.abs(exL) <= RANK_TOL, mult, 0).sum(axis=1)
        # edge types
        cnt, prod, du, dv = [], [], [], []
        for x, y in self.edges:
            cnt.append(a[:, x] * a[:, y])
            prod.append(deg[:, x] * deg[:, y])
            du += [deg[:, y], deg[:, x]]
            dv += [deg[:, x], deg[:, y]]
        for i in range(k):
            if self.c[i]:
                cnt.append(a[:, i] * (a[:, i] - 1) / 2)
                prod.append(deg[:, i] ** 2)
                has = a[:, i] >= 2
                du.append(np.where(has, deg[:, i], np.nan))
                dv.append(np.where(has, deg[:, i], np.nan))
        cnt = np.stack(cnt, axis=1)
        prod = np.stack(prod, axis=1)
        m = cnt.sum(axis=1)
        T = cnt.shape[1]
        R = np.zeros(M)
        seen = np.zeros((M, T), dtype=bool)
        for t in range(T):
            same = prod == prod[:, t:t + 1]
            first = ~(same[:, :t]).any(axis=1)
            tot = np.where(same, cnt, 0).sum(axis=1)
            R += np.where(first & (tot > 0), tot / np.sqrt(prod[:, t]), 0.0)
        own = np.maximum(np.where((cv == 0) & (a >= 2), 2.0, 0.0), np.where((cv == 1) & (a >= 2), 1.0, 0.0))
        ecc = np.maximum(self.ecc_base, own)
        out = dict(
            n=n, m=m, rA=rA.astype(float), rL=rL.astype(float), l1=l1, l2=l2, mu1=mu1, mu2=mu2,
            sA=np.zeros(M), sL=2 * m, R=R, rad=ecc.min(axis=1), dia=ecc.max(axis=1),
            connected=np.ones(M, dtype=bool), deg=deg,
            du=np.stack(du, axis=1) if du else np.full((M, 1), np.nan),
            dv=np.stack(dv, axis=1) if dv else np.full((M, 1), np.nan),
        )
        return C.prepare(out)

    def sgraph(self, a):
        import structured as S
        return S.blowup(self.edges, [int(x) for x in a], self.c, self.describe(a))

    def describe(self, a):
        return f"{self.name}{list(self.edges)}c{''.join(map(str, self.c))}a{','.join(str(int(x)) for x in a)}"


def encode_g6(A):
    """graph6 for any n (1- or 4-byte size header)."""
    A = np.asarray(A)
    n = A.shape[0]
    head = bytes([n + 63]) if n <= 62 else bytes([126, 63 + (n >> 12 & 63), 63 + (n >> 6 & 63), 63 + (n & 63)])
    iu = np.triu_indices(n, 1)
    order = np.lexsort((iu[0], iu[1]))          # column-major upper triangle: (0,1),(0,2),(1,2),...
    bits = A[iu[0][order], iu[1][order]].astype(np.uint8)
    pad = (-len(bits)) % 6
    bits = np.concatenate([bits, np.zeros(pad, np.uint8)]).reshape(-1, 6)
    vals = bits @ (1 << np.arange(5, -1, -1)) + 63
    return (head + bytes(vals.astype(np.uint8).tolist())).decode()
