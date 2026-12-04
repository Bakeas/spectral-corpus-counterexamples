"""Validate blowup.py against the full-matrix evaluator (invariants.py) and check its enumeration.

1. Invariants: random labelled base graphs (H, c) with k = 1..5 and random sizes 1..smax (all
   labels and sizes allowed, including the redundant ones the enumeration skips); every case is
   compared with invariants.invariants_batch on the explicit adjacency matrix: rank(A), rank(L),
   lambda1, lambda2, mu1, mu2, Randic, radius, diameter, m, degree set, directed edge-degree pairs.
2. Conjectures: all remaining open conjectures (or all open ones) on a subsample, both evaluators:
   identical defined/violated flags and margins within 1e-7 relative.
3. Enumeration: for n = 2..8, the blow-ups listed by enumerate_sizes (k <= 5) are pairwise
   non-isomorphic, and they are exactly the connected graphs on n vertices with at most 5 twin
   classes (compared with graphgen.connected_graphs, counts checked against OEIS A001349).

Usage: python -I test_blowup.py [--cases 12000] [--smax 9] [--conj-sample 2000] [--seed 7] [--kmax 5]
Exit status 1 on any disagreement.
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
from collections import defaultdict
import numpy as np

import blowup as B
import conjectures as C
import graphgen
import invariants as I
import structured as S


def twin_classes(A):
    n = A.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    Ac = A + np.eye(n, dtype=A.dtype)
    for u in range(n):
        for v in range(u + 1, n):
            if (A[u] == A[v]).all() or (Ac[u] == Ac[v]).all():
                parent[find(u)] = find(v)
    return len({find(x) for x in range(n)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', type=int, default=12000)
    ap.add_argument('--smax', type=int, default=9)
    ap.add_argument('--conj-sample', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--kmax', type=int, default=5, help='largest base graph (twin classes)')
    ap.add_argument('--all-open', action='store_true', help='use all open conjectures, not only remaining')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    bases = B.base_graphs(args.kmax)
    fails = 0

    # ---------------------------------------------------------------- 1. invariants
    cases = []          # (Labelled, sizes)
    while sum(len(a) for _, a in cases) < args.cases:
        name, k, edges = bases[int(rng.integers(len(bases)))]
        c = tuple(int(x) for x in rng.integers(0, 2, size=k))
        if k == 1:
            c = (1,)
        lab = B.Labelled(k, edges, c, name)
        a = rng.integers(1, args.smax + 1, size=(int(rng.integers(5, 40)), k))
        a = a[a.sum(axis=1) >= 2]
        if len(a):
            cases.append((lab, a))
    flat = []
    for lab, a in cases:
        G = lab.batch(a)
        for r in range(len(a)):
            flat.append((lab, a[r], {key: G[key][r] for key in G}))
    by_n = defaultdict(list)
    for q, (lab, a, g) in enumerate(flat):
        by_n[int(a.sum())].append(q)
    full = [None] * len(flat)
    for n, qs in by_n.items():
        Fb = I.invariants_batch(np.stack([flat[q][0].sgraph(flat[q][1]).adjacency() for q in qs]))
        for t, q in enumerate(qs):
            full[q] = {key: Fb[key][t] for key in Fb}
    for q, (lab, a, g) in enumerate(flat):
        f = full[q]
        bad = []
        for key in ('rA', 'rL', 'rad', 'dia', 'm'):
            if g[key] != f[key]:
                bad.append((key, g[key], f[key]))
        for key in ('l1', 'l2', 'mu1', 'mu2', 'R', 'sL'):
            if abs(g[key] - f[key]) > 1e-9 * max(1.0, abs(f[key])):
                bad.append((key, g[key], f[key]))
        if set(g['deg'].tolist()) != set(f['deg'].tolist()):
            bad.append(('deg', None, None))
        pg = {(x, y) for x, y in zip(g['du'].tolist(), g['dv'].tolist()) if x == x}
        pf = {(x, y) for x, y in zip(f['du'].tolist(), f['dv'].tolist()) if x == x}
        if pg != pf:
            bad.append(('edge pairs', None, None))
        if bad:
            fails += 1
            if fails <= 10:
                print('MISMATCH', lab.describe(a), bad)
    print(f'1. invariants: {len(flat)} cases, {len(cases)} labelled base graphs, {fails} mismatches, '
          f'{time.time() - t0:.1f} s', flush=True)

    # ---------------------------------------------------------------- 2. conjectures
    conjs = C.load_conjectures()
    if not args.all_open and os.path.exists(os.path.join('data', 'known_refuted.csv')):
        import csv
        known = {int(r['id']) for r in csv.DictReader(open(os.path.join('data', 'known_refuted.csv'), encoding='utf-8'))}
        conjs = [c for c in conjs if c.id not in known]
    pick = rng.choice(len(flat), size=min(args.conj_sample, len(flat)), replace=False)
    groups = defaultdict(list)
    for q in pick:
        groups[int(flat[q][1].sum())].append(q)
    cfail = 0
    for n, qs in groups.items():
        # structured side: re-batch per labelled graph, then reorder
        Gb = {}
        rows = []
        for q in qs:
            lab, a, _ = flat[q]
            rows.append(lab.batch(a[None]))
        Gb = {key: np.concatenate([r[key] for r in rows]) if rows[0][key].ndim == 1 else None for key in rows[0]}
        for key in ('deg', 'du', 'dv', 'temp', 'emask', 'tdu', 'tdv'):
            w = max(r[key].shape[1] for r in rows)
            fill = False if key == 'emask' else np.nan
            arr = np.full((len(rows), w), fill, dtype=rows[0][key].dtype)
            for t, r in enumerate(rows):
                arr[t, :r[key].shape[1]] = r[key][0]
                if key in ('deg', 'temp'):
                    arr[t, r[key].shape[1]:] = r[key][0, 0]
            Gb[key] = arr
        Gf = C.prepare(I.invariants_batch(np.stack([flat[q][0].sgraph(flat[q][1]).adjacency() for q in qs])))
        for c in conjs:
            m1, ok1, v1 = c.evaluate(Gb)
            m2, ok2, v2 = c.evaluate(Gf)
            bad = (ok1 != ok2) | (v1 != v2)
            both = ok1 & ok2
            if both.any():
                bad[both] |= np.abs(m1[both] - m2[both]) > 1e-7 * np.maximum(1, np.abs(m2[both]))
            if bad.any():
                cfail += 1
                if cfail <= 10:
                    w = int(np.nonzero(bad)[0][0])
                    print('CONJ MISMATCH', c.id, c.infix, flat[qs[w]][0].describe(flat[qs[w]][1]),
                          m1[w], ok1[w], m2[w], ok2[w])
    print(f'2. conjectures: {len(conjs)} x {len(pick)} graphs, {cfail} (conjecture, n) mismatches, '
          f'{time.time() - t0:.1f} s', flush=True)

    # ---------------------------------------------------------------- 3. enumeration
    efail = 0
    for n in range(2, 9):
        enum = []
        for name, k, edges in bases:
            for c in B.labellings(k, edges):
                lab = B.Labelled(k, edges, c, name)
                for a in B.enumerate_sizes(k, edges, c, n, n):
                    enum.append(lab.sgraph(a).adjacency())
        E = np.stack(enum) if enum else np.zeros((0, n, n), np.uint8)
        G = graphgen.connected_graphs(n)
        tw = np.array([twin_classes(A) for A in G])
        target = G[tw <= args.kmax]
        ke = {tuple(x) for x in graphgen.iso_key(E).tolist()} if len(E) else set()
        kt = [tuple(x) for x in graphgen.iso_key(target).tolist()]
        ok = len(E) == len(target) and len(ke) == len(E) and set(kt) == ke and len(set(kt)) == len(kt)
        if not ok:
            efail += 1
        print(f'3. n = {n}: enumerated {len(E)}, connected graphs with <= {args.kmax} twin classes {len(target)}, '
              f'distinct keys {len(ke)} / {len(set(kt))}  {"ok" if ok else "MISMATCH"}', flush=True)
    print(f'total {time.time() - t0:.1f} s; failures: invariants {fails}, conjectures {cfail}, enumeration {efail}')
    sys.exit(1 if (fails or cfail or efail) else 0)


if __name__ == '__main__':
    main()
