"""Fast evaluator for structured graphs ("bundle blow-ups"), exact in structure.

A structured graph has k parts. Part i has size s_i and is either a clique (c_i = 1) or an
independent set (c_i = 0). Two parts are related in one of three ways:
  'J'  complete join (every vertex of one part adjacent to every vertex of the other);
  'M'  perfect matching aligned by index (vertex r of part i ~ vertex r of part j; needs s_i = s_j);
  none (no edges).
Parts linked by 'M' relations form bundles; all parts of a bundle have the same size s_b.

This covers twin-class blow-ups of a base graph H (Step 2), pendant vertices on every vertex of a
part (a new independent part of the same size, matched to it), perfect matchings between equal
parts, coronas, windmills, rook graphs K_m x K_2, the cluster graphs T(m, s) of gap-is-one, ...

Spectra. The partition into parts is equitable. R^n splits into
  * the quotient space (one indicator vector per part): A acts as the symmetric quotient
    S_ij = e_ij / sqrt(s_i s_j) (S_ij = sqrt(s_i s_j) for 'J', 1 for 'M', S_ii = c_i (s_i - 1));
  * for every bundle b, the space of vectors that sum to zero inside each part of b, which is
    R^{k_b} (x) 1^perp: A acts as B_b (x) I, with B_b[i, i] = -c_i and B_b[i, j] = 1 for 'M'
    (a complete join sends zero-sum vectors to 0). Every eigenvalue of B_b has multiplicity s_b - 1.
  The Laplacian is the same with diag(d) - S and diag(d_b) - B_b. For a bundle made of one part
  this gives -1 (clique) or 0 (independent) for A and d + 1 or d for L.
Distances. Breadth-first search on the orbits of the stabiliser of a source vertex (the vertices
  of a part with the same index as the source, the other vertices of that part, or a whole part
  outside the source's bundle). These orbits form an equitable partition, so the search is exact.
Randić index, degrees and the directed edge-degree pairs follow from the part sizes.

APIs
  SGraph(sizes, cliques, rel, name)       rel: {(i, j): 'J' | 'M'}
  g.adjacency()                           full 0/1 matrix (for validation and small graphs)
  batch(graphs)                           batch-invariant dict, same keys as invariants_batch
  g.hp()                                  60-digit invariants (mpmath), exact ranks
  classify(conj, H)                       'violated' | 'holds' | 'undefined' at 60 digits
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # needed under python -I
import math
import numpy as np
import mpmath as mp

import conjectures as C
import invariants as I
from verify_hp import exact_rank, _z, _check, Undefined

RANK_TOL = I.RANK_TOL


class SGraph:
    def __init__(self, sizes, cliques, rel, name=''):
        self.sizes = [int(s) for s in sizes]
        self.k = len(self.sizes)
        if any(s < 1 for s in self.sizes):
            raise ValueError('part sizes must be >= 1')
        self.cliq = [int(bool(c)) if s >= 2 else 0 for c, s in zip(cliques, self.sizes)]
        self.rel = {}
        for (i, j), t in rel.items():
            if i == j or t not in ('J', 'M'):
                raise ValueError(f'bad relation {(i, j, t)}')
            a, b = min(i, j), max(i, j)
            if (a, b) in self.rel and self.rel[(a, b)] != t:
                raise ValueError(f'conflicting relations for {(a, b)}')
            if t == 'M' and self.sizes[a] != self.sizes[b]:
                raise ValueError('a matching needs parts of equal size')
            self.rel[(a, b)] = t
        self.name = name
        self.nb = [[] for _ in range(self.k)]
        for (a, b), t in self.rel.items():
            self.nb[a].append((b, t))
            self.nb[b].append((a, t))
        parent = list(range(self.k))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for (a, b), t in self.rel.items():
            if t == 'M':
                parent[find(a)] = find(b)
        self.bundle = [find(i) for i in range(self.k)]
        self.bundles = {}
        for i, b in enumerate(self.bundle):
            self.bundles.setdefault(b, []).append(i)
        self.deg = [self.cliq[i] * (self.sizes[i] - 1)
                    + sum(self.sizes[j] if t == 'J' else 1 for j, t in self.nb[i]) for i in range(self.k)]
        self.n = sum(self.sizes)

    def __repr__(self):
        return f'SGraph({self.name or self.sizes}, n={self.n})'

    # ------------------------------------------------------------------ full matrix
    def adjacency(self):
        off = np.cumsum([0] + self.sizes)
        A = np.zeros((self.n, self.n), dtype=np.uint8)
        for i in range(self.k):
            if self.cliq[i]:
                A[off[i]:off[i + 1], off[i]:off[i + 1]] = 1
        for (a, b), t in self.rel.items():
            if t == 'J':
                A[off[a]:off[a + 1], off[b]:off[b + 1]] = 1
                A[off[b]:off[b + 1], off[a]:off[a + 1]] = 1
            else:
                r = np.arange(self.sizes[a])
                A[off[a] + r, off[b] + r] = 1
                A[off[b] + r, off[a] + r] = 1
        np.fill_diagonal(A, 0)
        return A

    # ------------------------------------------------------------------ distances
    def _cls_nbrs(self, X, b0):
        t, j = X
        inb = self.bundle[j] == b0
        out = []
        for l, r in self.nb[j]:
            if r == 'J':
                if self.bundle[l] == b0:
                    out.append(('s', l))
                    if self.sizes[l] >= 2:
                        out.append(('o', l))
                else:
                    out.append(('a', l))
            else:
                out.append((t, l) if inb else ('a', l))
        if self.cliq[j]:
            if inb:
                if t == 's':
                    out.append(('o', j))
                else:
                    out.append(('s', j))
                    if self.sizes[j] >= 3:
                        out.append(('o', j))
            else:
                out.append(('a', j))
        return out

    def eccentricities(self):
        """Eccentricity of the vertices of each part (inf if the graph is disconnected)."""
        out = []
        for i in range(self.k):
            b0 = self.bundle[i]
            total = sum(2 if (self.bundle[j] == b0 and self.sizes[j] >= 2) else 1 for j in range(self.k))
            dist = {('s', i): 0}
            frontier = [('s', i)]
            d = 0
            while frontier:
                d += 1
                new = []
                for X in frontier:
                    for Y in self._cls_nbrs(X, b0):
                        if Y not in dist:
                            dist[Y] = d
                            new.append(Y)
                frontier = new
            out.append(max(dist.values()) if len(dist) == total else math.inf)
        return out

    # ------------------------------------------------------------------ edge types
    def edge_types(self):
        """[(count of undirected edges, d_u, d_v)] per edge type."""
        s, d = self.sizes, self.deg
        out = []
        for (a, b), t in self.rel.items():
            out.append((s[a] * s[b] if t == 'J' else s[a], d[a], d[b]))
        for i in range(self.k):
            if self.cliq[i]:
                out.append((s[i] * (s[i] - 1) // 2, d[i], d[i]))
        return out

    def _bundle_mats(self):
        """[(parts, size, B)] for every bundle with size >= 2 (B: integer numpy matrix)."""
        out = []
        for b, parts in self.bundles.items():
            sb = self.sizes[parts[0]]
            if sb < 2:
                continue
            pos = {p: q for q, p in enumerate(parts)}
            B = np.zeros((len(parts), len(parts)), dtype=np.int64)
            for p in parts:
                B[pos[p], pos[p]] = -self.cliq[p]
                for l, t in self.nb[p]:
                    if t == 'M':
                        B[pos[p], pos[l]] = 1
            out.append((parts, sb, B))
        return out

    # ------------------------------------------------------------------ float invariants
    def float_inv(self):
        k, s, d = self.k, self.sizes, self.deg
        S = np.zeros((k, k))
        for (a, b), t in self.rel.items():
            S[a, b] = S[b, a] = math.sqrt(s[a] * s[b]) if t == 'J' else 1.0
        for i in range(k):
            S[i, i] = self.cliq[i] * (s[i] - 1)
        D = np.diag(np.array(d, dtype=float))
        va, ma = [I.snap_integers(np.linalg.eigvalsh(S))], [np.ones(k)]
        vl, ml = [I.snap_integers(np.linalg.eigvalsh(D - S))], [np.ones(k)]
        for parts, sb, B in self._bundle_mats():
            Bf = B.astype(float)
            ea = I.snap_integers(np.linalg.eigvalsh(Bf))
            el = I.snap_integers(np.linalg.eigvalsh(np.diag([float(d[p]) for p in parts]) - Bf))
            va.append(ea)
            ma.append(np.full(len(ea), sb - 1.0))
            vl.append(el)
            ml.append(np.full(len(el), sb - 1.0))
        va, ma, vl, ml = map(np.concatenate, (va, ma, vl, ml))

        def top2(v, m):
            o = np.argsort(-v, kind='stable')
            v, m = v[o], m[o]
            return v[0], (v[0] if m[0] >= 2 else v[1]) if self.n >= 2 else np.nan

        l1, l2 = top2(va, ma)
        mu1, mu2 = top2(vl, ml)
        ecc = self.eccentricities()
        counts = {}
        epairs = set()
        for c, du, dv in self.edge_types():
            counts[du * dv] = counts.get(du * dv, 0) + c
            epairs.add((du, dv))
            epairs.add((dv, du))
        ps = sorted(counts)
        R = float(np.sum(np.array([counts[p] for p in ps], dtype=float) / np.sqrt(np.array(ps, dtype=float)))) if ps else 0.0
        m = sum(c for c, _, _ in self.edge_types())
        ep = sorted(epairs)
        return dict(
            n=float(self.n), m=float(m),
            rA=float(self.n - ma[np.abs(va) <= RANK_TOL].sum()),
            rL=float(self.n - ml[np.abs(vl) <= RANK_TOL].sum()),
            l1=l1, l2=l2, mu1=mu1, mu2=mu2, sA=0.0, sL=2.0 * m, R=R,
            rad=float(min(ecc)), dia=float(max(ecc)), connected=bool(np.isfinite(max(ecc))),
            deg=np.array(sorted(set(d)), dtype=float),
            du=np.array([p[0] for p in ep], dtype=float), dv=np.array([p[1] for p in ep], dtype=float),
        )

    # ------------------------------------------------------------------ 60-digit invariants
    def hp(self):
        k, s, d = self.k, self.sizes, self.deg
        S = mp.matrix(k, k)
        Q = [[0] * k for _ in range(k)]
        for (a, b), t in self.rel.items():
            S[a, b] = S[b, a] = mp.sqrt(s[a] * s[b]) if t == 'J' else mp.mpf(1)
            Q[a][b] = s[b] if t == 'J' else 1
            Q[b][a] = s[a] if t == 'J' else 1
        for i in range(k):
            S[i, i] = mp.mpf(self.cliq[i] * (s[i] - 1))
            Q[i][i] = self.cliq[i] * (s[i] - 1)
        SL = mp.diag([mp.mpf(x) for x in d]) - S
        QL = [[(d[i] if i == j else 0) - Q[i][j] for j in range(k)] for i in range(k)]
        ea = mp.eigsy(S, eigvals_only=True)
        el = mp.eigsy(SL, eigvals_only=True)
        va = [(_z(ea[i]), 1) for i in range(k)]
        vl = [(_z(el[i]), 1) for i in range(k)]
        rA, rL = exact_rank(Q), exact_rank(QL)
        for parts, sb, B in self._bundle_mats():
            BL = np.diag([d[p] for p in parts]) - B
            eb = mp.eigsy(mp.matrix(B.tolist()), eigvals_only=True)
            ebl = mp.eigsy(mp.matrix(BL.tolist()), eigvals_only=True)
            va += [(_z(eb[i]), sb - 1) for i in range(len(parts))]
            vl += [(_z(ebl[i]), sb - 1) for i in range(len(parts))]
            rA += (sb - 1) * exact_rank(B.tolist())
            rL += (sb - 1) * exact_rank(BL.tolist())

        def top2(v):
            v = sorted(v, key=lambda x: -x[0])
            return v[0][0], (v[0][0] if v[0][1] >= 2 else v[1][0])

        l1, l2 = top2(va)
        mu1, mu2 = top2(vl)
        ecc = self.eccentricities()
        if not math.isfinite(max(ecc)):
            raise Undefined('graph is disconnected')
        counts = {}
        epairs = set()
        for c, du, dv in self.edge_types():
            counts[du * dv] = counts.get(du * dv, 0) + c
            epairs.add((du, dv))
            epairs.add((dv, du))
        R = mp.fsum(c / mp.sqrt(p) for p, c in counts.items())
        m = sum(c for c, _, _ in self.edge_types())
        return dict(n=self.n, rA=rA, rL=rL, l1=l1, l2=l2, mu1=mu1, mu2=mu2, sA=mp.mpf(0),
                    sL=mp.mpf(2 * m), R=R, rad=int(min(ecc)), dia=int(max(ecc)),
                    pdeg=sorted(set(d)), epairs=sorted(epairs))


def batch(graphs):
    """Batch-invariant dict (same keys as invariants.invariants_batch) for a list of SGraphs,
    with conjectures.prepare applied. deg holds the distinct part degrees (padded by repetition,
    which does not change a maximum); du/dv hold the distinct directed edge-degree pairs."""
    rows = [g.float_inv() for g in graphs]
    N = len(rows)
    kmax = max(len(r['deg']) for r in rows)
    emax = max(max(len(r['du']) for r in rows), 1)
    deg = np.empty((N, kmax))
    du = np.full((N, emax), np.nan)
    dv = np.full((N, emax), np.nan)
    for q, r in enumerate(rows):
        deg[q] = r['deg'][0]
        deg[q, :len(r['deg'])] = r['deg']
        du[q, :len(r['du'])] = r['du']
        dv[q, :len(r['dv'])] = r['dv']
    out = {key: np.array([r[key] for r in rows], dtype=float) for key in I.GLOBAL_KEYS}
    out['connected'] = np.array([r['connected'] for r in rows])
    out['deg'], out['du'], out['dv'] = deg, du, dv
    return C.prepare(out)


# ---------------------------------------------------------------------- 60-digit evaluation
def _ev(e, H, env):
    x = _ev_raw(e, H, env)
    return _z(x) if isinstance(x, mp.mpf) else x


def _ev_raw(e, H, env):
    """Same semantics as verify_hp._ev_raw; max-v runs over the part degrees and max-v-u over
    the directed edge-degree pairs (env holds degrees instead of vertex indices)."""
    t = e[0]
    if t == 'const':
        return mp.mpf(e[1])
    if t == 'atom':
        a = e[1]
        if a in C.GLOBAL_ATOMS:
            return mp.mpf(H[a])
        n = H['n']
        if a.startswith('deg_'):
            return mp.mpf(env[a[-1]])
        if a.startswith('temp_'):
            dd = env[a[-1]]
            return mp.mpf(dd) / (n - dd)
        if a.startswith('w_'):
            return 1 / mp.sqrt(mp.mpf(env[a[2]] * env[a[3]]))
        raise KeyError(a)
    if t == 'maxv':
        return max(_check(_ev(e[1], H, {'v': dd})) for dd in H['pdeg'])
    if t == 'maxe':
        if not H['epairs']:
            raise Undefined('no edges')
        return max(_check(_ev(e[1], H, {'u': du, 'v': dv})) for du, dv in H['epairs'])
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


def hp_margin(conj, H):
    L = _check(_ev(conj.ast[1], H, {}))
    R = _check(_ev(conj.ast[2], H, {}))
    if not (mp.isfinite(L) and mp.isfinite(R)):
        raise Undefined('non-finite side')
    return L, R, _z(R - L)


def classify(conj, H, tol=C.TOL):
    """'violated' | 'holds' | 'undefined' at 60 digits, plus the margin (or None)."""
    try:
        L, R, m = hp_margin(conj, H)
    except (Undefined, ZeroDivisionError, ValueError):
        return 'undefined', None
    return ('violated' if -m > tol * max(1, abs(L), abs(R)) else 'holds'), m


# ---------------------------------------------------------------------- constructors
def blowup(base_edges, sizes, cliques, name=''):
    """Twin-class blow-up of a base graph H on len(sizes) vertices: vertex i becomes a clique
    (cliques[i] = 1) or an independent set of size sizes[i]; parts adjacent in H are joined."""
    return SGraph(sizes, cliques, {(a, b): 'J' for a, b in base_edges}, name)
