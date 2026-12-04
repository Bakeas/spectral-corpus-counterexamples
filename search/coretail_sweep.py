"""Core-plus-tail sweep: twin-class blow-ups H[c; a] of connected base graphs H with k = 5..7
vertices in which at most F parts are large (the "core") and every other part is a single vertex
(the "tail").

Motivation: several NEW witnesses have this shape, e.g. #2583591 = K(8,7,6) plus a vertex joined
to 7 of the 8-part plus a pendant (k = 6 twin classes, 3 large), #2595020 = K106 joined to two
non-adjacent vertices each with a pendant, #1901672. The blow-up sweep (Step 2) covered every
graph with <= 5 twin classes only up to n = 36 for k = 5, and nothing with 6 or 7 twin classes.

Enumeration, per labelled base graph (H, c) with c canonical under Aut(H) (blowup.labellings):
  * core set S = the parts with a_i >= 2: it contains every clique part (c_i = 1), |S| <= F(k);
  * core sizes run over GRID (every size 2..10, then steps of about 15 %, up to GMAX), total
    n <= NMAX; tail parts have size 1;
  * blowup.reduce_sizes: no two parts that would merge into one twin class, canonical under the
    automorphisms fixing c (the candidate set is closed under them), so the parts are exactly the
    twin classes and each graph appears once;
  * k = 5 graphs with n <= 36 are skipped (already in runs/blowup).
Evaluator: blowup.Labelled.batch (quotient matrix, exact structure, validated by test_blowup.py).
Sweep loop, checkpoints and outputs (closest.csv, hits.csv with the 60-digit status, summary.json):
blowup_sweep.run_unit / sweep / finish, driven by this module's plan.

Usage:
  python -I coretail_sweep.py --plan                 (count graphs)
  python -I coretail_sweep.py --bench 60             (time 60 sampled units, estimate the run)
  python -I coretail_sweep.py --workers 8            (full run, resumable) -> runs/coretail
  python -I coretail_sweep.py --check-enum 12        (each graph once, parts = twin classes, n <= 12)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import itertools
import json
import math
import time
import multiprocessing as mp
from functools import lru_cache

import numpy as np

import blowup as B
import blowup_sweep as BS

UNIT_TARGET = 60000
CFG = dict(nmax=200, gmax=160, ratio=1.15, fmax={5: 3, 6: 3, 7: 2}, skip_k5_upto=36, skip_covered=None)


def grid(gmax, ratio):
    g = list(range(2, 11))
    x = 10
    while True:
        x = max(x + 1, int(round(x * ratio)))
        if x > gmax:
            return g
        g.append(x)


def set_cfg(cfg):
    CFG.update(cfg)
    CFG['fmax'] = {int(k): int(v) for k, v in CFG['fmax'].items()}
    config_sizes.cache_clear()


@lru_cache(maxsize=1)
def bases():
    return tuple(b for b in B.base_graphs(7) if b[1] >= 5)


@lru_cache(maxsize=8)
def config_sizes(bi, c):
    """All size vectors (sorted by n) for the labelled base graph bases()[bi] with labelling c."""
    name, k, edges = bases()[bi]
    F = CFG['fmax'][k]
    G = np.array(grid(CFG['gmax'], CFG['ratio']), dtype=np.int64)
    ones = [i for i in range(k) if c[i]]
    if len(ones) > F:
        return np.zeros((0, k), np.int64)
    rest = [i for i in range(k) if not c[i]]
    blocks = []
    for f in range(max(1, len(ones)), F + 1):
        for extra in itertools.combinations(rest, f - len(ones)):
            S = ones + list(extra)
            mesh = np.stack(np.meshgrid(*([G] * f), indexing='ij'), axis=-1).reshape(-1, f)
            mesh = mesh[mesh.sum(axis=1) + (k - f) <= CFG['nmax']]
            a = np.ones((len(mesh), k), np.int64)
            a[:, S] = mesh
            blocks.append(a)
    if not blocks:
        return np.zeros((0, k), np.int64)
    a = B.reduce_sizes(k, edges, c, np.concatenate(blocks))
    if k == 5:
        a = a[a.sum(axis=1) > CFG['skip_k5_upto']]
    if CFG.get('skip_covered'):         # (nmax, gmax) of an earlier run on the same grid, as many core parts
        nprev, gprev = CFG['skip_covered']
        a = a[~((a.sum(axis=1) <= nprev) & (a.max(axis=1) <= gprev))]
    n = a.sum(axis=1)
    return a[np.lexsort((np.arange(len(a)), n))]


def unit_sizes(u):
    name, k, edges = bases()[u['base']]
    a = config_sizes(u['base'], tuple(u['c']))
    if u['ns'] > 1:
        step = math.ceil(len(a) / u['ns'])
        a = a[u['s'] * step:(u['s'] + 1) * step]
    return B.Labelled(k, edges, tuple(u['c']), name), a


BS.unit_sizes = unit_sizes          # blowup_sweep.run_unit / finish resolve units through this


def _count_config(job):
    bi, c, cfg = job
    set_cfg(cfg)
    a = config_sizes(bi, c)
    if not len(a):
        return bi, c, []
    ns = math.ceil(len(a) / UNIT_TARGET)
    step = math.ceil(len(a) / ns)
    n = a.sum(axis=1)
    return bi, c, [(s, ns, int(min(step, len(a) - s * step)), int(n[s * step])) for s in range(ns)]


def make_plan(workers):
    jobs = []
    for bi, (name, k, edges) in enumerate(bases()):
        for c in B.labellings(k, edges):
            if sum(c) <= CFG['fmax'][k]:
                jobs.append((bi, c, CFG))
    with mp.Pool(workers) as pool:
        res = pool.map(_count_config, jobs, chunksize=16)
    units = []
    for bi, c, slices in res:
        k = bases()[bi][1]
        for s, ns, cnt, n0 in slices:
            units.append(dict(k=k, base=bi, c=list(c), s=s, ns=ns, graphs=cnt, n0=n0))
    units.sort(key=lambda u: (u['n0'], u['k'], u['base'], u['c'], u['s']))
    for i, u in enumerate(units):
        u['id'] = i
    return units


def _init(ids, cfg):
    _InitWithCfg(cfg)(ids)


def check_enum(nmax, workers):
    """For n <= nmax: every listed graph has exactly k twin classes and no two are isomorphic."""
    import networkx as nx
    import test_blowup as T
    set_cfg(dict(CFG, nmax=nmax, skip_k5_upto=0))
    by_n = {}
    for bi, (name, k, edges) in enumerate(bases()):
        for c in B.labellings(k, edges):
            a = config_sizes(bi, c)
            lab = B.Labelled(k, edges, c, name)
            for row in a:
                A = lab.sgraph(row).adjacency()
                if T.twin_classes(A) != k:
                    print('TWIN-CLASS MISMATCH', lab.describe(row))
                    return 1
                by_n.setdefault(int(row.sum()), []).append(nx.from_numpy_array(A))
    bad = 0
    for n, gs in sorted(by_n.items()):
        h = {}
        for g in gs:
            h.setdefault(nx.weisfeiler_lehman_graph_hash(g, iterations=4), []).append(g)
        dup = sum(1 for grp in h.values() for i in range(len(grp)) for j in range(i + 1, len(grp))
                  if nx.is_isomorphic(grp[i], grp[j]))
        bad += dup
        print(f'n = {n}: {len(gs)} graphs, {dup} isomorphic pairs', flush=True)
    print(f'enumeration check n <= {nmax}: {"ok" if not bad else "DUPLICATES"}')
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmax', type=int, default=CFG['nmax'])
    ap.add_argument('--gmax', type=int, default=CFG['gmax'])
    ap.add_argument('--ratio', type=float, default=CFG['ratio'])
    ap.add_argument('--fmax', type=int, nargs=3, default=[CFG['fmax'][5], CFG['fmax'][6], CFG['fmax'][7]],
                    help='largest number of core parts for k = 5, 6, 7')
    ap.add_argument('--out', default=os.path.join('runs', 'coretail'))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--bench', type=int, default=0)
    ap.add_argument('--check-enum', type=int, default=0)
    ap.add_argument('--skip-covered', type=int, nargs=2, default=None, metavar=('NMAX', 'GMAX'),
                    help='skip graphs an earlier run already tested: n <= NMAX and every part <= GMAX '
                         '(same ratio, and that run allowed at least as many core parts)')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    set_cfg(dict(nmax=args.nmax, gmax=args.gmax, ratio=args.ratio, fmax=dict(zip((5, 6, 7), args.fmax)),
                 skip_covered=args.skip_covered))
    if args.check_enum:
        sys.exit(check_enum(args.check_enum, args.workers))
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    units = make_plan(args.workers)
    tot = {}
    for u in units:
        tot[u['k']] = tot.get(u['k'], 0) + u['graphs']
    print(f'grid {grid(CFG["gmax"], CFG["ratio"])}', flush=True)
    print(f'units {len(units)}; graphs per k: {tot}; total {sum(tot.values()):,} ({time.time() - t0:.0f} s)',
          flush=True)
    json.dump(dict(cfg=CFG, units=units), open(os.path.join(args.out, 'plan.json'), 'w'))
    if args.plan:
        return
    ids = BS.remaining_ids()
    if args.bench:
        rng = np.random.default_rng(0)
        # stratified by k: sample units in proportion to their graph counts
        w = np.array([u['graphs'] for u in units], float)
        pick = [units[i] for i in rng.choice(len(units), size=min(args.bench, len(units)), replace=False,
                                             p=w / w.sum())]
        with mp.Pool(args.workers, initializer=_init, initargs=(ids, CFG)) as pool:
            pool.map(BS._noop, range(args.workers))
            tb = time.time()
            res = pool.map(BS.run_unit, pick, chunksize=1)
        wall = time.time() - tb
        g = sum(r['graphs'] for r in res)
        cpu = sum(r['secs'] for r in res)
        hits = sum(len(r['hits']) for r in res)
        print(f'bench: {len(pick)} units, {g:,} graphs, wall {wall:.1f} s with {args.workers} workers '
              f'-> {g / wall:,.0f} graphs/s; per worker {g / cpu:,.0f} graphs/s; {hits} float hits in the sample')
        total = sum(u['graphs'] for u in units)
        print(f'estimated full run: {total / (g / wall) / 3600:.2f} h', flush=True)
        return
    args.nmax = [CFG['nmax'], CFG['gmax'], CFG['ratio'], args.fmax, args.skip_covered]   # identifies the state
    # blowup_sweep.sweep starts its pool with its module-level _init(ids): give the workers CFG too
    BS._init = _InitWithCfg(dict(CFG))
    BS.sweep(units, args)


class _InitWithCfg:
    """Picklable worker initialiser: this module's configuration, then the conjectures to test."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, ids):
        set_cfg(self.cfg)
        import conjectures as C
        keep = set(ids)
        BS._W['conjs'] = [c for c in C.load_conjectures() if c.id in keep]


if __name__ == '__main__':
    main()
